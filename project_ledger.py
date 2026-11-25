"""Tamper-evident project journal (local blockchain)."""
import glob, hashlib, json, os, platform, shutil, sys, time
from datetime import datetime, timezone

LEDGER_FILE = "project_ledger.json"
SNAP_DIR = "ledger_snapshots"          # copies of each logged file version (named by hash)

def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

class Block:
    def __init__(self, index, timestamp, event_type, data, previous_hash, hash=None):
        self.index, self.timestamp = index, timestamp
        self.event_type, self.data, self.previous_hash = event_type, data, previous_hash
        self.hash = hash or self.compute_hash()

    def compute_hash(self):
        body = json.dumps({"index": self.index, "timestamp": self.timestamp, "event_type": self.event_type,
                           "data": self.data, "previous_hash": self.previous_hash}, sort_keys=True)
        return hashlib.sha256(body.encode("utf-8")).hexdigest()

    def to_dict(self):
        return {"index": self.index, "timestamp": self.timestamp, "event_type": self.event_type,
                "data": self.data, "previous_hash": self.previous_hash, "hash": self.hash}

class Blockchain:
    def __init__(self, path=LEDGER_FILE, snapshots=True):
        self.path, self.snapshots, self.chain = path, snapshots, []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.chain = [Block(d["index"], d["timestamp"], d["event_type"], d["data"],
                                    d["previous_hash"], d["hash"]) for d in json.load(f)]

    def _save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump([b.to_dict() for b in self.chain], f, indent=2, ensure_ascii=False)

    def add_event(self, event_type, data):
        prev = self.chain[-1] if self.chain else None
        b = Block(len(self.chain), now_utc(), event_type, data, prev.hash if prev else "0" * 64)
        self.chain.append(b); self._save()
        return b

    def start_project(self, name, author, description=""):
        if self.chain:
            raise RuntimeError("Ledger already started: never recreate it, it would erase your real start date.")
        return self.add_event("GENESIS", {
            "project": name, "author": author, "description": description,
            "python": sys.version.split()[0], "platform": platform.platform(),
            "local_time": datetime.now().astimezone().isoformat(timespec="seconds"),
            "timezone": time.tzname[0]})

    def note(self, text):
        return self.add_event("NOTE", {"note": text})

    def backfill(self, items):
        """items = [(claimed_date 'YYYY-MM-DD', 'what was done'), ...] - work done before the ledger existed."""
        for claimed, text in items:
            self.add_event("BACKFILL", {"claimed_date": claimed, "note": text,
                "warning": "Declared by the author. The block timestamp is the real time of this entry."})

    def _last_logged(self, path):
        key = os.path.abspath(path)
        for b in reversed(self.chain):
            if b.event_type == "FILE" and b.data["abspath"] == key:
                return b.data
        return None

    def log_file(self, path, note=""):
        """Record the current version of a file. Returns None if it did not change since the last log."""
        sha = sha256_file(path)
        last = self._last_logged(path)
        if last and last["sha256"] == sha:
            return None
        snap = None
        if self.snapshots and os.path.getsize(path) < 25_000_000:
            os.makedirs(SNAP_DIR, exist_ok=True)
            snap = os.path.join(SNAP_DIR, f"{sha[:16]}_{os.path.basename(path)}")
            if not os.path.exists(snap):
                shutil.copy2(path, snap)
        return self.add_event("FILE", {
            "file": os.path.basename(path), "abspath": os.path.abspath(path),
            "status": "NEW" if last is None else "CHANGED", "sha256": sha,
            "previous_sha256": last["sha256"] if last else None,
            "size_bytes": os.path.getsize(path), "snapshot": snap, "note": note})

    def log_all(self, paths=None, note=""):
        paths = paths or sorted(set(glob.glob("*.ipynb") + glob.glob("*.py") + glob.glob("*.csv")))
        done = [(p, b.data["status"]) for p in paths if (b := self.log_file(p, note))]
        print("Logged:", done if done else "nothing changed since the last log")
        return done

    def is_valid(self):
        for i, b in enumerate(self.chain):
            if b.hash != b.compute_hash():
                return False, f"Block {b.index}: content was modified."
            if i == 0 and (b.event_type != "GENESIS" or b.previous_hash != "0" * 64):
                return False, "Block 0 is not a valid genesis block."
            if i > 0:
                if b.previous_hash != self.chain[i - 1].hash:
                    return False, f"Block {b.index}: broken link with block {b.index - 1}."
                if b.timestamp < self.chain[i - 1].timestamp:
                    return False, f"Block {b.index}: timestamp earlier than the previous block."
        return True, "Chain intact."

    def files_status(self):
        seen, rows = set(), []
        for b in reversed(self.chain):
            if b.event_type == "FILE" and b.data["abspath"] not in seen:
                seen.add(b.data["abspath"]); p = b.data["abspath"]
                ok = os.path.exists(p) and sha256_file(p) == b.data["sha256"]
                rows.append((b.data["file"], "matches last log" if ok else "MODIFIED or missing since last log (run log_all)"))
        return rows

    def table(self):
        import pandas as pd
        rows = []
        for b in self.chain:
            d = b.data
            what = d.get("note") or d.get("description") or ""
            if b.event_type == "FILE": what = f"{d['status']} {d['file']} | {what}"
            if b.event_type == "BACKFILL": what = f"(claimed {d['claimed_date']}) {what}"
            if b.event_type == "GENESIS": what = f"{d['project']} - {d['author']}"
            rows.append({"block": b.index, "recorded_at_utc": b.timestamp, "type": b.event_type,
                         "what": what, "hash": b.hash[:12] + "..."})
        return pd.DataFrame(rows)

    def anchor_text(self):
        g, h = self.chain[0], self.chain[-1]
        return (f"LEDGER ANCHOR\nproject: {g.data['project']}\nblocks: {len(self.chain)}\n"
                f"genesis block recorded at: {g.timestamp}\ngenesis hash: {g.hash}\n"
                f"latest block: #{h.index} at {h.timestamp}\nlatest hash: {h.hash}")

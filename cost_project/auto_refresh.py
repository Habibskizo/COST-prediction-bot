"""Automatic refresh of the notebook, the dashboard check and the presentation after every new cloud ledger commit.

    pythonw auto_refresh.py            # scheduled task "COST auto refresh" (hourly) and the git post-merge hook
    python  auto_refresh.py --force    # refresh now even if nothing new was pulled
    python  auto_refresh.py --no-pull  # do not run `git pull` first (used by the post-merge hook: the pull just happened)

What it does, unattended, only when GitHub brought something new (a new forward run or a new ledger block):
  1. `git pull --ff-only` (this PC is a pull-only mirror: GitHub Actions is the only ledger writer).
  2. Executes COST_Research_Pipeline.ipynb top to bottom in a fresh kernel into a temporary copy.
     The copy replaces the notebook only if every cell ran and the notebook's own checks all PASS;
     otherwise the previous notebook is kept and a Windows alert + GitHub issue is raised.
  3. Guard: blockchain_ledger.json must be byte-identical before and after. If the run changed it, the
     GitHub version is restored with `git checkout` and an alert is raised (the mirror never writes the chain).
  4. Rebuilds presentation/COST_Prediction_Bot.pptx from the new notebook outputs (presentation/build_deck.py).
  5. Runs tests/dashboard_smoke.py: the running dashboard re-reads the data itself every 5 minutes.
Nothing here trains, tunes or chooses anything new: the notebook re-runs its frozen, pre-registered pipeline.
It never commits or pushes. Log: cost_project/auto_refresh_log.txt (untracked).
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NB = os.path.join(ROOT, "COST_Research_Pipeline.ipynb")
RUN = os.path.join(ROOT, "COST_Research_Pipeline.autorun.ipynb")
PREV = os.path.join(ROOT, "AUDIT_BACKUP_20261121", "COST_Research_Pipeline_autorefresh_previous.ipynb")
BC = os.path.join(ROOT, "blockchain_ledger.json")
LOG = os.path.join(HERE, "auto_refresh_log.txt")
STATE = os.path.join(HERE, "auto_refresh_state.json")
LOCK = os.path.join(HERE, "auto_refresh.lock")
PY = os.path.join(os.path.dirname(sys.executable), "python.exe") if sys.executable.lower().endswith("pythonw.exe") else sys.executable
GIT = shutil.which("git") or r"C:\Program Files\Git\cmd\git.exe"
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S UTC ", time.gmtime()) + msg
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    try:
        print(line)
    except Exception:
        pass


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def sh(args, timeout=600, env=None):
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=timeout, creationflags=NOWIN, env=env)


def toast(title, text):
    ps = ("[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null;"
          "$t = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
          "$x = $t.GetElementsByTagName('text'); $x[0].AppendChild($t.CreateTextNode($env:AR_T)) > $null;"
          "$x[1].AppendChild($t.CreateTextNode($env:AR_M)) > $null;"
          "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("
          "'{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe')"
          ".Show([Windows.UI.Notifications.ToastNotification]::new($t))")
    try:
        subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], env={**os.environ, "AR_T": title, "AR_M": text[:240]},
                       capture_output=True, timeout=60, creationflags=NOWIN)
    except Exception as e:
        log(f"toast failed: {e}")


def problem(msgs):
    log("PROBLEM: " + "; ".join(msgs))
    try:                                   # same alert path as the ledger health check: toast + one GitHub issue per day
        sys.path.insert(0, HERE)
        import auto_ledger
        auto_ledger.alert([f"auto-refresh: {m}" for m in msgs])
    except Exception as e:
        log(f"alert via auto_ledger failed ({e}); toast only")
        toast("COST auto refresh: action needed", "; ".join(msgs))


def current_key():
    fs = glob.glob(os.path.join(HERE, "results", "forward_*_summary.json"))
    end = max((json.load(open(p, encoding="utf-8"))["data_end"] for p in fs), default=None)
    chain = json.load(open(BC, encoding="utf-8"))
    return {"forward_data_end": end, "ledger_blocks": len(chain), "ledger_tip": chain[-1]["hash"]}


def check_run(path):
    """Every cell ran, no FAIL line, and the final '<n> / <n> checks passed' line is present."""
    nb = json.load(open(path, encoding="utf-8"))
    errs, fails, summary = [], [], None
    for i, c in enumerate(nb["cells"]):
        for o in c.get("outputs", []):
            if o.get("output_type") == "error":
                errs.append(f"cell {i}: {o.get('ename')}: {str(o.get('evalue'))[:120]}")
            t = "".join(o.get("text", "")) + "".join(o.get("data", {}).get("text/markdown", ""))
            for line in t.splitlines():
                s = line.strip().strip("*")
                if s.startswith("FAIL"):
                    fails.append(f"cell {i}: {s[:140]}")
                if "checks passed" in s:
                    summary = s
    ok = not errs and not fails and summary is not None
    if summary:
        a, _, b = summary.split(" checks passed")[0].partition(" / ")
        ok = ok and a.strip().split()[-1] == b.strip()
    return ok, errs, fails, summary


def refresh(force=False, pull=True):
    if pull:
        r = sh([GIT, "pull", "--ff-only", "-q", "origin", "main"], timeout=300)
        if r.returncode != 0:
            log("git pull failed (will retry next hour): " + r.stderr.strip()[-200:])
    key = current_key()
    old = json.load(open(STATE, encoding="utf-8")) if os.path.exists(STATE) else {}
    if not force and old.get("key") == key:
        log(f"nothing new (forward data to {key['forward_data_end']}, {key['ledger_blocks']} blocks): skip")
        return 0
    today = time.strftime("%Y-%m-%d", time.gmtime())
    if not force and old.get("failed_key") == key and old.get("failed_on") == today:
        log(f"same data failed earlier today ({old.get('failed_reason')}): next retry tomorrow or on new data")
        return 0
    log(f"=== refresh start: {key} (previous {old.get('key')}) ===")

    def failed(code, reason):                                  # remember the failure: one retry per day, one alert per day
        json.dump({**old, "failed_key": key, "failed_on": today, "failed_reason": reason},
                  open(STATE, "w", encoding="utf-8"), indent=1)
        return code
    t0 = time.time()
    bc_before = sha(BC)

    # 1. execute the notebook into a temporary copy
    # The notebook is read-only by default; on this PC it keeps logging file versions to project_ledger.json as
    # before. The decision chain stays off (this PC is a mirror: only GitHub Actions writes blockchain_ledger.json).
    r = sh([PY, "-m", "nbconvert", "--to", "notebook", "--execute", "--ExecutePreprocessor.timeout=-1",
            "--output", os.path.basename(RUN), NB], timeout=4 * 3600, env={**os.environ, "COST_LOG_PROJECT_LEDGER": "1"})
    bc_after = sha(BC)
    if bc_after != bc_before:                                 # the mirror must never write the chain
        sh([GIT, "checkout", "--", "blockchain_ledger.json"])
        problem([f"notebook run changed blockchain_ledger.json; GitHub version restored (sha now {sha(BC)[:16]})"])
    if r.returncode != 0 or not os.path.exists(RUN):
        problem([f"notebook execution failed (exit {r.returncode}): {r.stderr.strip()[-300:]}",
                 "previous notebook, deck and screenshots kept"])
        if os.path.exists(RUN):
            os.remove(RUN)
        return failed(2, "notebook execution failed")
    ok, errs, fails, summary = check_run(RUN)
    if not ok:
        problem([f"notebook checks not all passed ({summary}); errors {errs[:3]}; FAIL {fails[:3]}",
                 f"failed run kept as {os.path.basename(RUN)}; previous notebook, deck and screenshots kept"])
        return failed(3, f"notebook checks: {summary}")
    shutil.copy2(NB, PREV)                                    # one rolling backup of the notebook it replaces
    os.replace(RUN, NB)
    log(f"notebook updated: {summary}, {time.time() - t0:.0f} s")

    # 2. presentation
    try:
        sys.path.insert(0, os.path.join(HERE, "presentation"))
        import build_deck
        path, v = build_deck.build(NB)
        log(f"deck rebuilt: {os.path.relpath(path, ROOT)} | review to {v['END_LONG']}: {v['HEAD_USD']} ({v['HEAD_RET']}), "
            f"{v['BLOCKS']} blocks")
    except BaseException as e:
        problem([f"presentation rebuild failed: {e!r}"])
        return failed(4, "presentation rebuild failed")

    # 3. dashboard check (the running Streamlit app re-reads the data every 5 minutes; nothing to restart)
    d = sh([PY, os.path.join(HERE, "tests", "dashboard_smoke.py")], timeout=1200)
    last = (d.stdout.strip().splitlines() or ["(no output)"])[-1]
    if d.returncode != 0:
        problem([f"dashboard check failed: {last[:200]}"])
    else:
        log(last)

    json.dump({"key": key, "refreshed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "notebook_checks": summary, "deck": os.path.relpath(path, ROOT), "dashboard": last,
               "minutes": round((time.time() - t0) / 60, 1)}, open(STATE, "w", encoding="utf-8"), indent=1)
    toast("COST project refreshed", f"Notebook, deck and dashboard now to the {v['END_LONG']} close: "
                                    f"{v['HEAD_USD']} ({v['HEAD_RET']}), {v['BLOCKS']} ledger blocks.")
    log(f"=== refresh done in {(time.time() - t0) / 60:.1f} min ===")
    return 0


def main():
    if os.path.exists(LOCK) and time.time() - os.path.getmtime(LOCK) < 5 * 3600:
        log("another refresh is running (lock file): exit")
        return 0
    open(LOCK, "w").write(str(os.getpid()))
    try:
        return refresh(force="--force" in sys.argv, pull="--no-pull" not in sys.argv)
    except Exception:
        problem(["unexpected error: " + traceback.format_exc()[-400:]])
        return 9
    finally:
        os.remove(LOCK)


if __name__ == "__main__":
    sys.exit(main())

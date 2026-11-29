# Prompt for a friend: auto-compact setup + archive a cluttered project folder

> Copy everything below the line into Claude Code, opened in the project folder.

---

I'm working on a stock-prediction research project for the ticker <TICKER>. It has a notebook, a pipeline, a Streamlit dashboard and a hash-chained ledger. The folder has collected a lot of files. Please do two things.

## Part 1: Set up auto-compact so long sessions don't lose context
1. Load the `update-config` skill. In my user settings (`~/.claude/settings.json`), add an auto-compact window for the model I'm using now, keeping all existing settings:
   ```json
   "modelSettings": { "<current model id>": { "autoCompactWindow": 400000 } }
   ```
   With this, the conversation is summarized automatically once it reaches about 400k tokens, and the work continues without stopping. I can also run `/compact` myself at any time, with a focus, e.g. `/compact keep the archive plan and the list of files moved`.
2. Make sure nothing important lives only in the chat, because compaction keeps only a summary:
   - Create or update `CLAUDE.md` in the project with the project rules. The key ones:
     - no future information;
     - the final test is never re-tuned;
     - never delete without approval;
     - back up before editing.
   - Keep a running log in `AUDIT_NOTES.md` of every decision, file changed and test run.
   - Save durable facts about me and the project in your memory folder.
3. Show me the settings change and confirm it was saved.

## Part 2: Archive the clutter and keep only what matters
**Rule: archive, never delete.** Everything is moved, nothing is lost, and every move is recorded and verifiable.

1. **Read-only inventory first.** List every file, grouped as:
   - **KEEP (active):**
     - the main notebook;
     - the pipeline and code it imports;
     - the raw data and frozen configs;
     - the results files the notebook or dashboard read;
     - the ledgers (`blockchain_ledger.json`, `project_ledger.json`), `dashboard.py`, `requirements.txt`, `README`, `AUDIT_NOTES.md`, `CLAUDE.md`, and the tests.
   - **ARCHIVE:**
     - old notebook versions (`*_before_*`, `*_v1`, `*_run`, copies);
     - old script versions no longer imported;
     - one-off experiment outputs;
     - old logs;
     - superseded results;
     - duplicate data copies.
   - **JUNK, safe to ignore:** `__pycache__/`, `.ipynb_checkpoints/`, `.pytest_cache/`, `*.pyc`, `desktop.ini`. Add these to `.gitignore`; don't archive them.
   - **UNSURE:** anything you can't classify. Ask me.
2. **Prove that each ARCHIVE file is unused before moving it.** Grep the notebook's code cells, every `.py` file, `dashboard.py` and the tests for its name, and for the glob patterns they use (e.g. `results/forward_*`). If anything active reads it, it stays.
3. **Never move or edit these, even if they look old:**
   - the ledgers;
   - the frozen configs and the holdout or final-test lock;
   - the files the notebook hashes for its integrity checks;
   - data snapshots referenced by a ledger.
4. **Show me the plan:** a table of file → KEEP / ARCHIVE / UNSURE, with the reason. **Wait for my OK before moving anything.**
5. **After my OK:**
   - Create `archive_<short-reason>_<YYYY-MM-DD>/`, keeping the original subfolder structure inside it.
   - Write `SHA256SUMS.txt` with the hash of every file **before** moving it.
   - Move the files and verify their hashes in the archive.
   - Write `archive_.../README.md`: what was archived, why, and the date.
6. **Verify that nothing broke:**
   - Re-execute the notebook into a copy: `python -m nbconvert --to notebook --execute --output <NB>_check <NB>.ipynb`. It needs zero cell errors, all built-in checks PASS, and ledgers byte-identical (compare SHA-256 before and after).
   - Run the dashboard smoke test or the test suite if there is one.
   - If anything fails, move the file it needs back from the archive, and tell me.
7. **Record it:** add a section to `AUDIT_NOTES.md` with the date, the archive folder, the file count, why, and the verification results.

**Hand back to me:**
- before and after file counts;
- the archive folder name;
- what was kept and why;
- the test results;
- anything left UNSURE.

Label each result as *executed* or *not run*; never claim a test passed unless it ran.

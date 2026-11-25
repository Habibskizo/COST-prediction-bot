import argparse
import subprocess
import sys
from pathlib import Path
from qnt_paper_engine import run_daily

def main():
    ap = argparse.ArgumentParser(description="QNT paper-only daily runner")
    ap.add_argument("--update", action="store_true",
                    help="Run the existing update_qnt_data.py before processing.")
    ap.add_argument("--allow-missing-paper-ledger", action="store_true",
                    help="Run SQLite paper simulation without appending blockchain_ledger.json.")
    args = ap.parse_args()

    if args.update:
        updater = Path("update_qnt_data.py")
        if not updater.exists():
            raise FileNotFoundError(
                "update_qnt_data.py was not found. Put your already-working updater script "
                "in this project folder, or run it manually before this command."
            )
        subprocess.run([sys.executable, str(updater)], check=True)

    result = run_daily(require_paper_ledger=not args.allow_missing_paper_ledger)
    print(result)

if __name__ == "__main__":
    main()

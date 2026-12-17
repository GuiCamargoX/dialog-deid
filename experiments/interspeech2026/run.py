"""Run one published DIALOG-DeID experiment. Paths are relative to the repository root."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SCRIPTS = {
    "table2": "table2_time_compression/evaluate.py",
    "table3": "table3_metric_correlation/evaluate.py",
    "table4": "table4_meaning_preservation/audit.py",
    "table5": "table5_deidentification/evaluate.py",
    "clinical": "clinical_utility/evaluate.py",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="""\
  table1 --dataset ami      Public meetings: transcription and attribution
  table1 --dataset psychs   Restricted interviews: score prepared transcripts
  table2                    Time compression at 1.5×
  table3                    Correlations across Table 1 PSYCHS runs
  table4                    Cue drops and hard meaning flips
  table5                    Identifying-only de-identification F1
  clinical                  Leave-one-session-out severity prediction

Add --help after a command to see its inputs, e.g. run.py table5 --help.""",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=["table1", *SCRIPTS])
    if len(sys.argv) == 1:
        parser.print_help()
        return
    name = parser.parse_args(sys.argv[1:2]).experiment
    args = sys.argv[2:]
    if name == "table1":
        select = argparse.ArgumentParser(prog=f"{parser.prog} table1", add_help=False, allow_abbrev=False)
        select.add_argument("--dataset", choices=["ami", "psychs"], required=True)
        if not args or args in (["-h"], ["--help"]):
            select.print_help()
            print("For backend options: run.py table1 --dataset ami --help")
            return
        options, args = select.parse_known_args(args)
        script = f"table1_asr_performance/{options.dataset}.py"
    else:
        script = SCRIPTS[name]
    result = subprocess.run([sys.executable, HERE / script, *args], cwd=HERE.parents[1])
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()

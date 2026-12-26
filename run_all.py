"""Reproduce every result of the paper in one run.

Usage: python run_all.py           all six seeds (about 4 minutes on a laptop)
       python run_all.py --quick   the main seed only (about 30 seconds)
Outputs go to results/: experiment.json, faults.csv, cases.json, paper_numbers.json, robustness.json, figures/.
The figures are also copied to figures/, the folder that the paper includes them from."""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
QUICK = "--quick" in sys.argv
SEEDS = ["42"] if QUICK else ["42", "0", "1", "2", "3", "4"]
RES = os.path.join(HERE, "results")


def run(args):
    print("\n$ " + " ".join(os.path.basename(a) if a == PY else a for a in args), flush=True)
    subprocess.run(args, check=True, cwd=HERE)


run([PY, os.path.join("tests", "test_tdebt.py")])                                   # unit tests
run([PY, "case_studies.py", os.path.join(RES, "cases.json")])                       # Section 3
run([PY, "run_experiment.py", os.path.join("data", "noaa_first_1000.csv"), RES] + SEEDS)  # Section 4
run([PY, "paper_numbers.py", RES])                                                  # every number of Section 4
if not QUICK:
    run([PY, "robustness.py", os.path.join("data", "noaa_first_1000.csv"), RES])      # added: Section 4.6, Table 5
run([PY, "make_figures.py", RES, os.path.join(RES, "figures")])                     # wide Figure 5
if not QUICK:
    run([PY, "make_paper_figures.py", RES, os.path.join(RES, "figures")])            # added: Figures 3 to 8
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)                           # copy for the paper
for name in sorted(os.listdir(os.path.join(RES, "figures"))):                       # added: all figure files
    shutil.copy(os.path.join(RES, "figures", name), os.path.join(HERE, "figures", name))
print("\nDone. Results are in", RES)

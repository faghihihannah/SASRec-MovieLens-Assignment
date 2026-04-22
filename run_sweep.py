"""Launch main2.py for a small sweep over SASRec hyperparameters.

Appends one JSON-per-run record into experiment_results.txt.
"""
import subprocess
import sys

# (tag, extra CLI flags)
CONFIGS = [
    ("baseline",       []),
    ("blocks_1",       ["--num_blocks", "1"]),
    ("blocks_4",       ["--num_blocks", "4"]),
    ("hidden_100",     ["--hidden_units", "100"]),
    ("heads_2",        ["--num_heads", "2"]),
    ("maxlen_200",     ["--maxlen", "200"]),
]

COMMON = ["--num_epochs", "50", "--patience", "5", "--eval_users", "500"]

for tag, extra in CONFIGS:
    cmd = [sys.executable, "main2.py", "--tag", tag] + COMMON + extra
    print(f"\n>>> RUNNING {tag}: {' '.join(cmd)}")
    rc = subprocess.call(cmd)
    if rc != 0:
        print(f"!!! {tag} exited with {rc}")

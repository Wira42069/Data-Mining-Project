"""Lets each script in this folder import the `src` package when run as `python scripts/xx.py`.

It also limits the number of threads of the numeric libraries (OpenMP / BLAS) to one per
process unless set otherwise: parallel work comes from CHURN_N_JOBS worker processes, and
extra threads inside each process cost memory (on a low-memory laptop the k-nearest-
neighbour search inside KNN failed with MemoryError without this).
"""
import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

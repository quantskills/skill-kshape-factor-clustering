# Scripts

Install dependencies with `python -m pip install -r requirements.txt`. Run `run_kshape.py` from the repository root:

```bash
python scripts/run_kshape.py \
  --curves /path/to/train_curves.csv \
  --n-clusters 20 \
  --n-init 3 \
  --max-iter 50 \
  --output-dir /path/to/output \
  --train-start 2020-01-01 \
  --train-end 2023-12-31
```

The command writes a registered ranked factor set, assignments, metadata and receipts. Standardized shapes, shape centers and factor distance are saved as NPY files; assignments include shared lag and center distance. Outputs belong outside the repository or under an ignored directory.

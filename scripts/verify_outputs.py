#!/usr/bin/env python3
"""Compare pipeline outputs with the files submitted to the competition.
usage: python scripts/verify_outputs.py [OUT_DIR] [DATA_DIR]   (defaults: out/ or /content/out ; data/)
If DATA_DIR holds train.csv, differences are also reported separately for seen ZIPs (CPU only, byte-exact everywhere)
and new ZIPs (Kumo on GPU). A stub/CPU run is expected to match on seen ZIPs only."""
import sys, hashlib
from pathlib import Path
import numpy as np, pandas as pd
here = Path(__file__).resolve().parent.parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else next(p for p in (here / "out", Path("/content/out")) if p.exists())
ref = here / "reference" / "submitted"
T = "AffordabilityPercentageTrue"; status = 0
dd = Path(sys.argv[2]) if len(sys.argv) > 2 else here / "data"
seen = set(pd.read_csv(dd / "train.csv", dtype={"Zip": str}).Zip.str.zfill(5)) if (dd / "train.csv").exists() else None
for f in ("submission.csv", "housing_affordability_July2026_pickB.csv"):
    a = pd.read_csv(out / f, dtype={"Zip": str}); b = pd.read_csv(ref / f, dtype={"Zip": str})
    if len(a) != len(b) or not (a.Zip.values == b.Zip.values).all(): print(f, "ZIP ORDER/ROWS DIFFER"); status = 1; continue
    d = np.abs(a[T].to_numpy() - b[T].to_numpy()); exact = (out / f).read_bytes() == (ref / f).read_bytes()
    verdict = "BYTE-IDENTICAL" if exact else ("MATCH within 1e-3" if d.max() < 1e-3 else "DIFFERS (> 1e-3)")
    if d.max() >= 1e-3: status = 1
    if seen is not None:
        m = a.Zip.isin(seen).to_numpy(); print(f"  {f}: seen ZIPs max|diff|={d[m].max():.2e} (n={m.sum()}), new ZIPs max|diff|={d[~m].max():.2e} (n={(~m).sum()})")
    print(f"{f}: {verdict}  max|diff|={d.max():.2e}  RMSE of diff={np.sqrt((d**2).mean()):.2e}  sha256={hashlib.sha256((out/f).read_bytes()).hexdigest()[:16]}")
sys.exit(status)

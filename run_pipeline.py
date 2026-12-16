#!/usr/bin/env python3
"""Entry point: reads paths from SETTINGS.json (the only place they are set), then runs notebooks/housing_affordability_pipeline.py.
usage: python run_pipeline.py            (needs a CUDA GPU; see README.md)
       HC_STUB=1 python run_pipeline.py  (CPU smoke test, replaces Kumo by LightGBM; new-ZIP values will differ)"""
import json, os, runpy
from pathlib import Path
here = Path(__file__).resolve().parent
cfg = json.loads((here / "SETTINGS.json").read_text())
os.environ["DATA_DIR"] = str((here / cfg["RAW_DATA_DIR"]).resolve())
os.environ["HC_OUT"] = str((here / cfg["SUBMISSION_DIR"]).resolve())
runpy.run_path(str(here / "notebooks" / "housing_affordability_pipeline.py"), run_name="__main__")

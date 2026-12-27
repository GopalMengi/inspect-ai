"""Load an operator-prepared normal-only spatial patch memory (no pickle)."""
import os,json
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image
BASE=Path(__file__).resolve().parents[1]/"artifacts"/"dataset"
def root():return Path(os.getenv("INSPECT_DATASET_DIR",str(BASE)))
def enabled():return (root()/"model.npz").is_file() and (root()/"report.json").is_file()
@lru_cache(maxsize=1)
def model():
    if not enabled():raise RuntimeError("Dataset model unavailable. Run tools.fit_visa first.")
    from src.pipeline import G
    with np.load(root()/"model.npz",allow_pickle=False) as f:
        m=f["memory"];t=float(f["threshold"])
    kind=report()["method"]
    shape_ok=m.ndim==4 and (m.shape[1:]==(G,G,7) if kind=="patch_memory" else kind=="dinov2" and m.shape[1]==m.shape[2] and 1<=m.shape[1]<=64 and 1<=m.shape[-1]<=2048)
    if not shape_ok or not 1<=len(m)<=128 or not np.isfinite(m).all() or not np.isfinite(t) or t<=0:
        raise RuntimeError("Invalid dataset model artifact")
    return m,t
def report():return json.loads((root()/"report.json").read_text()) if enabled() else None
def sample(sample_id):
    from src.pipeline import N
    info=report()
    if not info:raise ValueError("No prepared dataset")
    item=next((x for x in info["samples"] if x["id"]==sample_id),None)
    if not item:raise ValueError("Unknown prepared sample")
    # Only import fixed operator-generated filenames, no user-supplied path.
    path=root()/"samples"/(sample_id+".png")
    with Image.open(path) as im:a=np.asarray(im.convert("RGB").resize((N,N)))
    mask=root()/"samples"/(sample_id+"-mask.png")
    m=None
    if mask.exists():
        with Image.open(mask) as im:m=np.asarray(im.convert("L").resize((N,N),Image.Resampling.NEAREST))>0
    return a,m

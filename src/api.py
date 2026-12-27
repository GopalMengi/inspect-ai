import base64,io
import numpy as np
from PIL import Image
from fastapi import HTTPException
from pydantic import BaseModel,Field
from typing import Literal
from functools import lru_cache
from src.common import create_app
from src.pipeline import sample,inspect,benchmark,N
app=create_app("InspectAI")
class Req(BaseModel):
    kind:Literal["normal","scratch","missing","contamination"]="scratch"
    seed:int=Field(default=314,ge=0,le=1_000_000)
    method:Literal["template","patch_memory","dinov2","dataset_patch","dataset_dino"]="patch_memory"
    threshold_multiplier:float=Field(default=1,ge=.3,le=3)
    image_b64:str|None=Field(default=None,max_length=2_500_000)
    sample_id:str|None=Field(default=None,max_length=30,pattern=r"^s[0-9]{3}$")
@app.post("/api/run")
def run(body:Req):
    if body.image_b64:
        try:
            raw=base64.b64decode(body.image_b64,validate=True)
            if len(raw)>1_800_000:raise ValueError()
            with Image.open(io.BytesIO(raw)) as im:
                if im.format not in {"JPEG","PNG","WEBP"} or im.width*im.height>4_000_000:raise ValueError()
                a=np.asarray(im.convert("RGB").resize((N,N)))
            m=None
        except Exception:raise HTTPException(400,"Upload a valid PNG, JPEG or WebP under 1.8 MB and 4 megapixels")
    elif body.sample_id:
        from src.dataset import sample as local_sample
        try:a,m=local_sample(body.sample_id)
        except (ValueError,OSError) as e:raise HTTPException(422,str(e))
    else:a,m=sample(body.seed,body.kind)
    try:return inspect(a,body.method,body.threshold_multiplier,m)
    except RuntimeError as err:raise HTTPException(503,str(err))
@app.get("/api/config")
def config():
    from src.dino import enabled
    from src.dataset import report
    return {"dinov2_enabled":enabled(),"dataset":report()}
@app.get("/api/benchmark")
@lru_cache(maxsize=1)
def bench():return benchmark()

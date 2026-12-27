"""Optional DINOv2 embeddings, using a local standard no-registers checkpoint.
Not required for the tested CPU-only baseline. Never downloads weights at request time.
"""
import os
from functools import lru_cache
import numpy as np
from PIL import Image
def enabled():return bool(os.getenv("DINOV2_MODEL_PATH"))
@lru_cache(maxsize=1)
def model():
    if not enabled():raise RuntimeError("DINOv2 disabled: configure DINOV2_MODEL_PATH with local weights")
    try:
        import torch
        from transformers import AutoImageProcessor,AutoModel
        path=os.environ["DINOV2_MODEL_PATH"]
        processor=AutoImageProcessor.from_pretrained(path,local_files_only=True)
        encoder=AutoModel.from_pretrained(path,local_files_only=True).eval()
        device=os.getenv("MODEL_DEVICE","cpu")
        return torch,processor,encoder.to(device),device
    except Exception as e:raise RuntimeError("Cannot load optional DINOv2. Install requirements-models.txt and provide local weights.") from e
def embeddings(images):
    torch,processor,encoder,device=model()
    outputs=[]
    with torch.inference_mode():
        for i in range(0,len(images),4):
            batch=processor(images=[Image.fromarray(a) for a in images[i:i+4]],return_tensors="pt")
            batch={k:v.to(device) for k,v in batch.items()}
            out=encoder(**batch).last_hidden_state[:,1:,:]
            side=int(out.shape[1]**.5)
            if side*side!=out.shape[1]:raise RuntimeError("Use a standard square-patch DINOv2 checkpoint without register tokens.")
            out=torch.nn.functional.normalize(out,dim=-1)
            outputs.append(out.reshape(-1,side,side,out.shape[-1]).cpu().numpy())
    return np.concatenate(outputs,axis=0).astype(np.float32)
@lru_cache(maxsize=1)
def fit():
    from src.pipeline import sample,score
    memory=embeddings([sample(s)[0] for s in range(24)])
    dev=embeddings([sample(s)[0] for s in range(100,112)])
    thresholds=[score(heatmap(e,memory)) for e in dev]
    return memory,float(np.quantile(thresholds,.95)*1.12)
def heatmap(feature,memory):
    from src.pipeline import N
    distance=(1-np.sum(feature[None]*memory,axis=-1)).min(0)
    return np.asarray(Image.fromarray(np.maximum(0,distance).astype(np.float32)).resize((N,N),Image.Resampling.BILINEAR))
def predict(a):
    memory,threshold=fit()
    return heatmap(embeddings([a])[0],memory),threshold

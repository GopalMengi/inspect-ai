"""Reproducible, spatially aligned patch-memory anomaly detector on synthetic components."""
import io,base64,time
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw
N=128;P=8;G=N//P
def sample(seed,kind="normal"):
    rng=np.random.default_rng(seed)
    im=Image.new("RGB",(N,N),(28,73,71));d=ImageDraw.Draw(im)
    d.rounded_rectangle((7,7,120,120),radius=8,fill=(38,112,92),outline=(190,192,103),width=2)
    for x in (20,42,86,107):
        d.line((x,14,x,112),fill=(156,143,78),width=2)
    for y in (22,48,76,103):
        d.line((12,y,115,y),fill=(140,130,68),width=1)
    for x in (19,80):
        for y in (20,80):
            d.rectangle((x,y,x+27,y+24),fill=(32,37,43),outline=(158,162,165),width=2)
            for i in range(4):d.line((x+4+i*6,y-3,x+4+i*6,y+3),fill=(190,190,185),width=2)
    d.rounded_rectangle((45,48,83,79),radius=5,fill=(24,32,40),outline=(180,182,174),width=2)
    d.ellipse((9,9,16,16),fill=(12,15,19));d.ellipse((112,112,119,119),fill=(12,15,19))
    mask=Image.new("L",(N,N),0);m=ImageDraw.Draw(mask)
    if kind=="scratch":
        x,y=int(rng.integers(10,45)),int(rng.integers(22,80));points=(x,y,x+65,y+21)
        d.line(points,fill=(228,224,210),width=5);m.line(points,fill=255,width=5)
    elif kind=="missing":
        x,y=[(19,20),(80,20),(19,80),(80,80)][int(rng.integers(0,4))]
        d.rectangle((x,y,x+27,y+24),fill=(36,113,91));m.rectangle((x,y,x+27,y+24),fill=255)
    elif kind=="contamination":
        x,y=int(rng.integers(20,90)),int(rng.integers(20,90));coords=(x,y,x+22,y+17)
        d.ellipse(coords,fill=(151,51,29));m.ellipse(coords,fill=255)
    elif kind!="normal":raise ValueError("Unknown defect type")
    a=np.asarray(im).astype(np.float32)
    a=np.clip(a*rng.uniform(.91,1.09)+rng.normal(0,2.4,a.shape)+rng.uniform(-4,4),0,255).astype(np.uint8)
    return a,np.asarray(mask)>0
def features(a):
    x=a.astype(np.float32)/255
    gray=x.mean(2)
    edge=np.abs(np.diff(gray,axis=0,prepend=gray[:1]))+np.abs(np.diff(gray,axis=1,prepend=gray[:,:1]))
    a=x.reshape(G,P,G,P,3).transpose(0,2,1,3,4)
    e=edge.reshape(G,P,G,P).transpose(0,2,1,3)
    return np.concatenate([a.mean((2,3)),a.std((2,3)),e.mean((2,3))[...,None]],axis=-1).astype(np.float32)
def raw(a,mode,ref,mem):
    if mode=="template":
        return np.abs(a.astype(np.float32)-ref).mean(2)/255
    q=features(a)
    d=np.sqrt(np.sum((mem-q[None])**2,axis=-1))
    v=d.min(axis=0)
    return np.asarray(Image.fromarray(v.astype(np.float32)).resize((N,N),Image.Resampling.BILINEAR))
def score(h):return float(np.quantile(h,.98))
@lru_cache(maxsize=1)
def train():
    # fixed independent fit / validation / test seeds
    normal=np.stack([sample(s)[0] for s in range(24)])
    ref=np.median(normal,axis=0);mem=np.stack([features(a) for a in normal])
    thresholds={}
    for mode in ("template","patch_memory"):
        val=[score(raw(sample(s)[0],mode,ref,mem)) for s in range(100,112)]
        thresholds[mode]=float(np.quantile(val,.95)*1.12)
    return ref,mem,thresholds
def png(a):
    out=io.BytesIO();Image.fromarray(a).save(out,format="PNG");return base64.b64encode(out.getvalue()).decode()
def inspect(a,mode="patch_memory",multiplier=1,ground_truth=None):
    if mode in {"dataset_patch","dataset_dino"}:
        from src.dataset import model,report
        mem,default_th=model();expected="dinov2" if mode=="dataset_dino" else "patch_memory"
        if report()["method"]!=expected:raise RuntimeError("Selected detector does not match the saved fit artifact")
        if mode=="dataset_dino":
            from src.dino import embeddings,heatmap,model as encoder
            encoder()
            t=time.perf_counter();q=embeddings([a])[0]
            if q.shape!=mem.shape[1:]:raise RuntimeError("DINOv2 encoder mismatch; use the same checkpoint as fitting")
            h=heatmap(q,mem)
        else:
            t=time.perf_counter();h=raw(a,"patch_memory",None,mem)
    elif mode=="dinov2":
        from src.dino import fit,predict
        fit() # cold initialization separate from inference timing
        t=time.perf_counter();h,default_th=predict(a)
    else:
        ref,mem,thresholds=train();t=time.perf_counter();h=raw(a,mode,ref,mem);default_th=thresholds[mode]
    s=score(h);th=default_th*multiplier
    latency=round((time.perf_counter()-t)*1000,3)
    intensity=np.clip(h/(max(th,1e-8)*3),0,1)
    # warm heat map overlay, no learned probability claim
    heat=np.stack([intensity,np.maximum(0,1-np.abs(intensity*2-1)),1-intensity],axis=-1)
    overlay=np.clip(a*(1-.65*intensity[...,None])+heat*255*(.65*intensity[...,None]),0,255).astype(np.uint8)
    return {"model":mode,"anomaly_score":round(s,5),"threshold":round(th,5),"defective":s>th,"latency_ms":latency,
       "input_png":png(a),"overlay_png":png(overlay),"mask_png":png(np.uint8(ground_truth)*255) if ground_truth is not None else None,
       "domain":"Operator-fitted dataset spatial patch memory; score is not a probability" if mode in {"dataset_patch","dataset_dino"} else "Synthetic aligned components; score is not a calibrated probability"}
def auc(y,s):
    # Mann-Whitney statistic with tie correction
    y=np.asarray(y,dtype=bool);s=np.asarray(s); pos=int(y.sum());neg=len(y)-pos
    if not pos or not neg:return None
    order=np.argsort(s);sorted_s=s[order];sorted_y=y[order]
    _,first,count=np.unique(sorted_s,return_index=True,return_counts=True)
    ranks=np.repeat(first+1+(count-1)/2,count)
    return float((ranks[sorted_y].sum()-pos*(pos+1)/2)/(pos*neg))
def benchmark():
    ref,mem,th=train();report=[]
    data=[sample(200+i,kind) for i,kind in enumerate(["normal","scratch","missing","contamination"]*8)]
    labels=[bool(mask.any()) for _,mask in data]
    for mode in ("template","patch_memory"):
        scores=[];px=[];truth=[];lat=[]
        for a,m in data:
            t=time.perf_counter();h=raw(a,mode,ref,mem);scores.append(score(h));lat.append((time.perf_counter()-t)*1000)
            px.append(h.ravel());truth.append(m.ravel())
        report.append({"method":mode,"images":len(data),"image_auroc":round(auc(labels,scores),5),"pixel_auroc":round(auc(np.concatenate(truth),np.concatenate(px)),5),
          "threshold_accuracy":sum((s>th[mode])==y for s,y in zip(scores,labels))/len(data),"p50_ms":round(float(np.median(lat)),3),"p95_ms":round(float(np.quantile(lat,.95)),3)})
    return {"dataset":"Synthetic aligned component images: 24 normal fit / 12 normal validation / 32 separate test images","results":report}

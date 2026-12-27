"""Fit a normal-only CPU patch memory on the official VisA 1-class CSV.

Use a separately downloaded VisA archive. This is a spatial patch baseline,
not the original PatchCore or DINOv2. Train/calibration/test never overlap.
"""
import argparse,csv,json,random
from pathlib import Path
import numpy as np
from PIL import Image
from src.pipeline import N,features,raw,score,auc

def load(root,p,mask=False):
    f=(root/p).resolve()
    if not f.is_relative_to(root.resolve()):raise ValueError("Path outside dataset root")
    with Image.open(f) as im:
        if mask:return np.asarray(im.convert("L").resize((N,N),Image.Resampling.NEAREST))>0
        return np.asarray(im.convert("RGB").resize((N,N),Image.Resampling.BILINEAR))

def fit(root,split,category,out,max_train=48,max_test=80,method="patch_memory"):
    with open(split,newline="",encoding="utf-8-sig") as f:
        reader=csv.reader(f);header=next(reader)
        if len(header)!=5:raise ValueError("Expected official five-column VisA split CSV")
        rows=[dict(zip(("object","split","label","image","mask"),r)) for r in reader if len(r)==5 and r[0]==category]
    rng=random.Random(42)
    normal=[r for r in rows if r["split"]=="train" and r["label"].lower()=="normal"]
    test=[r for r in rows if r["split"]=="test"]
    rng.shuffle(normal);rng.shuffle(test)
    if len(normal)<6 or len(test)<2:raise ValueError("Need at least 6 normal training and 2 test rows")
    take=normal[:min(max_train,len(normal))]
    k=max(2,len(take)//5);train=take[k:];val=take[:k]
    # Preserve both classes when truncating for laptop use.
    groups=[[r for r in test if (r["label"].lower()=="normal")==ok] for ok in (True,False)]
    test=groups[0][:max_test//2]+groups[1][:max_test-max_test//2]
    if not all(groups):raise ValueError("Test requires normal and anomalous images")
    paths=[{r["image"] for r in a} for a in (train,val,test)]
    if paths[0]&paths[1] or paths[0]&paths[2] or paths[1]&paths[2]:raise ValueError("Split leakage")
    if method=="dinov2":
        from src.dino import embeddings,heatmap
        memory=embeddings([load(root,r["image"]) for r in train])
        heat=lambda a:heatmap(embeddings([a])[0],memory)
    elif method=="patch_memory":
        memory=np.stack([features(load(root,r["image"])) for r in train])
        heat=lambda a:raw(a,"patch_memory",None,memory)
    else:raise ValueError("Unknown fit method")
    threshold=max(1e-8,float(np.quantile([score(heat(load(root,r["image"]))) for r in val],.95)*1.12))
    out.mkdir(parents=True,exist_ok=True);(out/"samples").mkdir(exist_ok=True)
    scores=[];labels=[];pixel_scores=[];pixel_truth=[];samples=[];seen={True:0,False:0}
    for r in test:
        a=load(root,r["image"]);label=r["label"].lower()!="normal";h=heat(a)
        scores.append(score(h));labels.append(label)
        m=load(root,r["mask"],True) if label and r.get("mask") else (None if label else np.zeros((N,N),bool))
        if m is not None:pixel_scores.append(h.ravel());pixel_truth.append(m.ravel())
        if seen[label]<4:
            sid=f"s{len(samples):03d}";seen[label]+=1
            Image.fromarray(a).save(out/"samples"/(sid+".png"))
            if m is not None:Image.fromarray(np.uint8(m)*255).save(out/"samples"/(sid+"-mask.png"))
            samples.append({"id":sid,"label":"anomaly" if label else "normal","source_path":r["image"]})
    np.savez_compressed(out/"model.npz",memory=memory,threshold=threshold)
    report={"dataset":"VisA / "+category,"source":"https://registry.opendata.aws/visa/","license":"CC BY 4.0","license_url":"https://creativecommons.org/licenses/by/4.0/","modifications":"Images resized to 128×128; masks binarized and resized; selected held-out examples only","credit":"Zou et al., SPot-the-Difference (2022), VisA dataset","method":method,"method_description":"frozen DINOv2 spatial patch-memory; no encoder fine-tuning" if method=="dinov2" else "spatial statistical patch-memory; no neural-network fine-tuning","train_normal":len(train),"calibration_normal":len(val),"test":len(test),"image_auroc":auc(labels,scores),"pixel_auroc":auc(np.concatenate(pixel_truth),np.concatenate(pixel_scores)) if pixel_truth else None,"threshold_accuracy":float(np.mean((np.array(scores)>threshold)==np.array(labels))),"threshold":threshold,"samples":samples}
    (out/"report.json").write_text(json.dumps(report,indent=2));return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--split",type=Path,required=True);p.add_argument("--category",default="pcb1");p.add_argument("--out",type=Path,default=Path("artifacts/dataset"));p.add_argument("--max-train",type=int,default=48);p.add_argument("--max-test",type=int,default=80);p.add_argument("--method",choices=["patch_memory","dinov2"],default="patch_memory");a=p.parse_args()
    if not 6<=a.max_train<=128 or not 2<=a.max_test<=500:p.error("max train 6–128, max test 2–500")
    print(json.dumps(fit(a.root,a.split,a.category,a.out,a.max_train,a.max_test,a.method),indent=2))

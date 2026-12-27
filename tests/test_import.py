import unittest,csv,tempfile,json,os
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import numpy as np
from src.pipeline import sample,inspect
from tools.fit_visa import fit
from src import dataset
class DatasetTest(unittest.TestCase):
    def test_artifact_workflow(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);rows=[]
            for i in range(14):
                spl="train" if i<8 else "test";kind="normal" if i<11 else "scratch";a,m=sample(i+500,kind)
                img=f"image{i}.png";msk=f"mask{i}.png";Image.fromarray(a).save(root/img)
                Image.fromarray(np.uint8(m)*255).save(root/msk)
                rows.append(dict(object="fixture",split=spl,label="normal" if kind=="normal" else "anomaly",image=img,mask=msk))
            split=root/"split.csv"
            with split.open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            out=root/"out";report=fit(root,split,"fixture",out,8,6)
            self.assertEqual(report["train_normal"]+report["calibration_normal"],8)
            self.assertEqual(report["test"],6)
            with patch.dict(os.environ,{"INSPECT_DATASET_DIR":str(out)}):
                dataset.model.cache_clear()
                try:
                    self.assertTrue(dataset.enabled());a,m=dataset.sample(report["samples"][0]["id"])
                    self.assertIn("anomaly_score",inspect(a,"dataset_patch",ground_truth=m))
                finally:dataset.model.cache_clear()

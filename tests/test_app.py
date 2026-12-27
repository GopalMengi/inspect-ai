import unittest
from fastapi.testclient import TestClient
from src.api import app
from src.pipeline import sample,inspect,benchmark,auc
class AppTests(unittest.TestCase):
    def test_ui(self):
        c=TestClient(app);self.assertEqual(c.get("/").status_code,200);self.assertEqual(c.get("/health").status_code,200)
    def test_score(self):
        n,_=sample(345,"normal");a,m=sample(345,"scratch")
        self.assertGreater(inspect(a)["anomaly_score"],inspect(n)["anomaly_score"]);self.assertTrue(m.any())
    def test_api(self):
        c=TestClient(app);self.assertEqual(c.post("/api/run",json={"image_b64":"invalid!"}).status_code,400);self.assertIn("overlay_png",c.post("/api/run",json={}).json())
    def test_bench(self):
        b=benchmark();self.assertEqual(len(b["results"]),2);self.assertGreater(b["results"][1]["pixel_auroc"],.5)
    def test_tied_auc(self):self.assertEqual(auc([0,1],[.5,.5]),.5)

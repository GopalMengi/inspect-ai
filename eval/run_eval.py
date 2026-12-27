from src.pipeline import benchmark
import json
from pathlib import Path
if __name__=="__main__":
    r=benchmark();Path("results").mkdir(exist_ok=True);Path("results/benchmark.json").write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))

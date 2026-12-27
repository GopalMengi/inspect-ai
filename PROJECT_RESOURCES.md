# InspectAI v0.2 — industrial quality station
## Try it now
Choose Good part, Scratch, Missing IC or Contamination. Run inference, inspect input/heatmap/ground truth, vary the score threshold or compare detectors. The synthetic training and evaluation pipeline is reproducible with `python -m eval.run_eval` (24 normal fit, 12 normal calibration, 32 independent test).

## Real dataset: VisA
VisA provides industrial images and pixel/image labels; registry: https://registry.opendata.aws/visa/ (CC BY 4.0). Cite Zou et al., SPot-the-Difference (2022), dataset and license. The full dataset is not included in this repository; download it separately. The official CSV has five columns (object, split, label, image path, mask path). The script fits a bounded subset of the chosen category (defaults 48 normal candidates, 80 test, with deterministic stratified subset selection). It reserves part of the original training set for calibration. It never uses the test set for fitting. Inspect the reported counts/results rather than assuming a test size. The script does not use a trainable classification head.

On the Mac (outside the repo, raw data can be large):
```bash
mkdir -p "$HOME/portfolio-data/visa"
# If you do not have the AWS CLI:
brew install awscli
aws s3 cp --no-sign-request \
  s3://amazon-visual-anomaly/VisA_20220922.tar \
  "$HOME/portfolio-data/visa/VisA_20220922.tar"
tar -tf "$HOME/portfolio-data/visa/VisA_20220922.tar" | head
tar -xf "$HOME/portfolio-data/visa/VisA_20220922.tar" \
  -C "$HOME/portfolio-data/visa"
git clone --depth 1 https://github.com/amazon-science/spot-diff.git \
  "$HOME/portfolio-data/spot-diff"
```
Locate the directory containing pcb1, pcb2, etc. If the archive created a nested VisA folder, use that nested path for --root.

From inspect-ai (activate existing venv):
```bash
source .venv/bin/activate
python -m tools.fit_visa \
  --root "$HOME/portfolio-data/visa" \
  --split "$HOME/portfolio-data/spot-diff/split_csv/1cls.csv" \
  --category pcb1 --method patch_memory
```
This generates artifacts/dataset/model.npz, report.json and up to eight labeled held-out gallery samples. Restart the API. The app shows imported gallery and fitted model. The real-data workflow was tested using a generated fixture that conforms to the CSV format; the full VisA archive and actual real-data metrics are not verified here.

## Optional pretrained DINOv2 real-data fit
Install extra requirements, download authorized local weights from https://huggingface.co/facebook/dinov2-small. Example:
```bash
pip install -r requirements-models.txt
python -c 'from huggingface_hub import snapshot_download; snapshot_download("facebook/dinov2-small",local_dir=".model_cache/dinov2-small")'
export DINOV2_MODEL_PATH="$PWD/.model_cache/dinov2-small"
export MODEL_DEVICE=cpu
python -m tools.fit_visa \
  --root "$HOME/portfolio-data/visa" \
  --split "$HOME/portfolio-data/spot-diff/split_csv/1cls.csv" \
  --category pcb1 --method dinov2 --out artifacts/dino_dataset
export INSPECT_DATASET_DIR="$PWD/artifacts/dino_dataset"
python -m uvicorn src.api:app --port 8001
```
Frozen encoder + fitted normal patch memory, not encoder fine-tuning. Use the same weights and processor for training and serving. This optional model-dependent mode was not executed in the packaging environment. On a constrained laptop, use fewer samples for a smoke run; then report the actual subset size. Never report a fabricated DINOv2 score.

For public CPU hosting, prefer the statistical artifact with small credited gallery. If publishing imported images or model artifacts, retain source, license and alteration credit and review data terms. Keep the raw archive and model downloads outside Git. A GPU/learned-mode container must include separately installed optional requirements and permitted model weights.

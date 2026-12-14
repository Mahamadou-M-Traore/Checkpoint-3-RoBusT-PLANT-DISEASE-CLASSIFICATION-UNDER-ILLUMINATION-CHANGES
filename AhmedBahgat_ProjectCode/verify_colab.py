"""
verify_colab.py - fresh-runtime check, NO training.

Use in a NEW Google Colab runtime (GPU optional):
    %run verify_colab.py

What it does:
  1. Finds checkpoint3_results/ (or clones it from GitHub).
  2. Downloads and unzips PlantVillage data.zip if the test images are missing, and
     prints the size and SHA-256 of the downloaded file.
  3. Loads the frozen TEST manifest and checks the SHA-256 of every test image.
  4. Reloads the six checkpoints (E1/E2 x seeds 2026, 11, 23), evaluates them on the
     clean test set and compares with tables/test_results_all_conditions.csv.
  5. Runs the five-image inference demo with the submitted checkpoint
     (E2_seed2026_best.pth) and compares with tables/inference_demo_outputs.csv.
"""
import hashlib
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torchvision import models

# ----------------------------- settings -----------------------------------
REPO_URL = ("https://github.com/Mahamadou-M-Traore/"
            "Checkpoint-3-RoBusT-PLANT-DISEASE-CLASSIFICATION-UNDER-ILLUMINATION-CHANGES")
DATA_URL = "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/data.zip"
EXPECTED_ZIP_BYTES = 2184723441          # size of the data.zip used for all results
REPORTED_OBJECT_ID = "fba30c6a7965e49be94b47a62f8aff6cfb1c35c27f475f22092b56db41745e84"
SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
SEEDS = [2026, 11, 23]
SUBMITTED = ("E2", 2026)
EXAMPLE_SEED = 2026                      # same seed as the notebook demo
TOL = 2e-3                               # tolerance for GPU/CPU differences
TOMATO_CLASSES = [
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]
SHORT = [c.replace("Tomato___", "") for c in TOMATO_CLASSES]
failures = []


def step(msg):
    print(f"\n=== {msg}")


def find_results_dir():
    """Return the folder that contains manifests/, tables/ and checkpoints/."""
    for m in Path(".").rglob("manifest_test_v3.csv"):
        if m.parent.name == "manifests":
            return m.parent.parent
    return None


# ---------------------------------------------------------------------------
step("1/6 Environment and files")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("python", sys.version.split()[0], "| torch", torch.__version__, "| device", device)

RES = find_results_dir()
if RES is None:
    print("checkpoint3_results not found locally: cloning the GitHub repository ...")
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "repo"], check=True)
    RES = find_results_dir()
if RES is None:
    raise SystemExit("Could not find manifests/manifest_test_v3.csv in the repository.")
print("Results folder:", RES)

df_test = pd.read_csv(RES / "manifests" / "manifest_test_v3.csv")
print("Test manifest rows:", len(df_test), "(expected 3639)")
if len(df_test) != 3639:
    failures.append("test manifest does not have 3639 rows")

# ---------------------------------------------------------------------------
step("2/6 Data (PlantVillage data.zip)")
if not Path(df_test.loc[0, "path"]).exists():
    print("Test images not found: downloading data.zip (about 2 GB) ...")
    subprocess.run(["wget", "-q", "-O", "data.zip", DATA_URL], check=True)
    subprocess.run(["unzip", "-q", "-o", "data.zip", "-d", "PlantVillage"], check=True)
if Path("data.zip").exists():
    size = Path("data.zip").stat().st_size
    h = hashlib.sha256()
    with open("data.zip", "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    print("data.zip size  :", size, "| expected", EXPECTED_ZIP_BYTES,
          "| match:", size == EXPECTED_ZIP_BYTES)
    print("data.zip SHA-256:", h.hexdigest())
    print("equals the object ID reported at download time:", h.hexdigest() == REPORTED_OBJECT_ID)
    if size != EXPECTED_ZIP_BYTES:
        print("WARNING: the downloaded file differs from the one used for the results.")
else:
    print("data.zip not present (images were already unzipped); size check skipped.")


# ---------------------------------------------------------------------------
step("3/6 Load test images and check their SHA-256 against the manifest")
_index = {}


def resolve(row):
    p = Path(row["path"])
    if p.exists():
        return p
    if not _index:                       # fallback: search by (class folder, file name)
        for q in Path("PlantVillage").rglob("*"):
            if q.is_file():
                _index[(q.parent.name, q.name)] = q
    return _index[(row["label"], row["sample_id"])]


X = np.empty((len(df_test), 3, SIZE, SIZE), dtype=np.uint8)
bad_hash = 0
for i, row in df_test.iterrows():
    data = resolve(row).read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        bad_hash += 1
    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    X[i] = np.asarray(im).transpose(2, 0, 1)
X = torch.from_numpy(X)
y = df_test["class_idx"].values
print(f"Images with a SHA-256 different from the manifest: {bad_hash} of {len(df_test)}")
if bad_hash:
    failures.append(f"{bad_hash} test images differ from the manifest")

mean_t = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
std_t = torch.tensor(STD, device=device).view(1, 3, 1, 1)


def load_model(exp, seed):
    model = models.mobilenet_v3_small()
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(SHORT))
    state = torch.load(RES / "checkpoints" / f"{exp}_seed{seed}_best.pth", map_location="cpu")
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def logits_for(model, xs, batch=256):
    out = []
    for i in range(0, len(xs), batch):
        x = xs[i:i + batch].to(device).float() / 255.0
        x = (x - mean_t) / std_t
        out.append(model(x).float().cpu())
    return torch.cat(out)


# ---------------------------------------------------------------------------
step("4/6 Reload the six checkpoints and evaluate on the clean test set")
ref_path = RES / "tables" / "test_results_all_conditions.csv"
ref = pd.read_csv(ref_path) if ref_path.exists() else None
rows, probs_submitted = [], None
for exp in ["E1", "E2"]:
    for seed in SEEDS:
        model = load_model(exp, seed)
        logits = logits_for(model, X)
        pred = logits.argmax(1).numpy()
        acc = accuracy_score(y, pred)
        f1 = f1_score(y, pred, average="macro", labels=list(range(len(SHORT))), zero_division=0)
        errors = int((pred != y).sum())
        row = {"model": exp, "seed": seed, "acc": round(acc, 4),
               "macro_f1": round(f1, 4), "errors": errors}
        if ref is not None:
            r = ref[(ref.experiment == exp) & (ref.seed == seed) & (ref.condition == "clean")].iloc[0]
            row["saved_macro_f1"] = round(float(r["macro_f1"]), 4)
            row["saved_errors"] = int(r["errors"])
            if abs(f1 - float(r["macro_f1"])) > TOL or abs(acc - float(r["acc"])) > TOL:
                failures.append(f"{exp} seed {seed}: differs from the saved table")
        rows.append(row)
        if (exp, seed) == SUBMITTED:
            probs_submitted = torch.softmax(logits, dim=1).numpy()
        del model
print(pd.DataFrame(rows).to_string(index=False))
if ref is None:
    print("WARNING: tables/test_results_all_conditions.csv not found; comparison skipped.")
sub = next(r for r in rows if (r["model"], r["seed"]) == SUBMITTED)
print(f"\nSubmitted checkpoint {SUBMITTED[0]}_seed{SUBMITTED[1]}_best.pth, clean test: "
      f"accuracy={sub['acc']}, macro-F1={sub['macro_f1']}, errors={sub['errors']} of {len(y)}")

# ---------------------------------------------------------------------------
step("5/6 Inference demo with the submitted checkpoint (5 held-out test images)")
demo_idx = np.random.RandomState(EXAMPLE_SEED).choice(len(df_test), size=5, replace=False)
demo = []
for idx in demo_idx:
    p = probs_submitted[idx]
    k = int(p.argmax())
    demo.append({"test_index": int(idx), "sample_id": df_test.loc[idx, "sample_id"],
                 "true_label": SHORT[int(y[idx])], "prediction": SHORT[k],
                 "confidence": round(float(p[k]), 4), "correct": k == int(y[idx])})
df_demo = pd.DataFrame(demo)
print(df_demo.to_string(index=False))
saved = RES / "tables" / "inference_demo_outputs.csv"
if saved.exists():
    s = pd.read_csv(saved)
    same = (s["test_index"].tolist() == df_demo["test_index"].tolist()
            and s["prediction"].tolist() == df_demo["prediction"].tolist())
    print("Same images and predictions as inference_demo_outputs.csv:", same)
    if not same:
        failures.append("inference demo differs from the saved demo table")

# ---------------------------------------------------------------------------
step("6/6 Result")
if failures:
    print("CHECK FAILED:")
    for f in failures:
        print(" -", f)
else:
    print("ALL CHECKS PASSED: setup, evaluation and inference reproduce the saved results.")

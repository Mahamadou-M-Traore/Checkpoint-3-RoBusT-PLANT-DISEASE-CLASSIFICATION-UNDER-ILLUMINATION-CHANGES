# Robust Plant Disease Classification under Illumination Changes

10-class tomato leaf classification with MobileNetV3-Small. E1 = flips only; E2 = flips + brightness 0.65–1.35.
Course: LCEN360 Deep Learning, Fall 2026, Istanbul Arel University.

## Repository content
| Item | Where |
|---|---|
| Executed notebook | `AhmedBahgat_PlantDisease_Checkpoint3.ipynb` |
| Requirements, configuration, environment | `requirements.txt`, `checkpoint3_results/run_config.json`, `checkpoint3_results/environment.json` |
| Class mapping and split manifests | `checkpoint3_results/manifests/` |
| Metric tables, per-seed results | `checkpoint3_results/tables/` |
| Figures (learning curves, errors, demos) | `checkpoint3_results/figures/` |
| TensorBoard logs (6 runs) | `checkpoint3_results/tensorboard_logs/` |
| Checkpoints (validation-selected, 3 seeds x E1/E2) | `checkpoint3_results/checkpoints/` |
| Fresh-runtime check | `verify_colab.py` |

**Size note.** The full folder `checkpoint3_results/` is too large for the submitted ZIP. The ZIP contains the notebook, this README, `manifests/`, `tables/`, `figures/`, the configuration files and the **submitted checkpoint** `E2_seed2026_best.pth`. The GitHub repository additionally holds the TensorBoard logs and all 6 checkpoints:
https://github.com/Mahamadou-M-Traore/Checkpoint-3-RoBusT-PLANT-DISEASE-CLASSIFICATION-UNDER-ILLUMINATION-CHANGES

## Setup
Open the notebook in Google Colab, choose **Runtime → Change runtime type → T4 GPU**.
Versions used: Python 3.13.18, CUDA 13.0, see `requirements.txt`.

## Data (exact source and version)
- Source: https://huggingface.co/datasets/mohanty/PlantVillage (license CC BY-SA 3.0), file `data.zip` from the `main` branch, downloaded by the notebook (about 2 GB). Raw images are not included.
- No commit revision was pinned. The file used for all reported results is identified by: downloaded on 2026-12-13, size 2,184,723,441 bytes, SHA-256 `fba30c6a7965e49be94b47a62f8aff6cfb1c35c27f475f22092b56db41745e84` (confirmed in a fresh Colab runtime). Check your download with `ls -l data.zip` (size) and `sha256sum data.zip`.
- Class mapping and split lists: `checkpoint3_results/manifests/` (`class_mapping.csv`, `manifest_train_v3.csv`, `manifest_val_v3.csv`, `manifest_test_v3.csv`).
- Preprocessing: resize to 224x224 (bilinear), scale to [0, 1], ImageNet mean/std normalisation. Training-only augmentation: E1 flips; E2 flips + brightness 0.65–1.35.

## Training and evaluation
**Runtime → Run all**: builds the splits (seed 2026), trains E1 and E2 with seeds 2026, 11, 23 (about 3 to 3.5 min per run on a T4, about 20 min for the six runs; the data download is extra), evaluates all conditions and creates `checkpoint3_results.zip`.

Expected outputs: the tables below; in section 11.2 of the notebook `Checkpoints checked: 6`, `Largest difference ... 0.00e+00` and `Reload test passed.`

## Submitted checkpoint
`E2_seed2026_best.pth`: MobileNetV3-Small (torchvision, ImageNet initialisation, all layers trainable, new 10-class head, 1,528,106 parameters), epoch selected by best **validation** macro-F1. It is a plain PyTorch `state_dict`. Clean test result of this checkpoint: accuracy 0.9953, macro-F1 0.9941, 17 errors in 3,639 images.

## Reload test and inference in a new runtime (no training)
In a new Colab runtime (no training), upload `verify_colab.py` and run `%run verify_colab.py`. It finds or clones `checkpoint3_results/`, downloads the data if needed (about 2 GB, a few minutes), checks the SHA-256 of the 3,639 test images against the manifest, reloads the six checkpoints, evaluates them on the clean test set, compares with `tables/test_results_all_conditions.csv`, and runs the five-image demo with the submitted checkpoint. Expected last line: `ALL CHECKS PASSED`. Our run in a fresh Colab T4 runtime ended with `ALL CHECKS PASSED` (0 of 3,639 images with a different SHA-256; the six checkpoints reproduced the saved accuracy, macro-F1 and error counts); the executed notebook is here: https://colab.research.google.com/drive/1r_sJK1mMECc3ONbvrCww9lrkFuZijQtR?usp=sharing For the submitted checkpoint E2 seed 2026 the test values should match the notebook (accuracy 0.9953, macro-F1 0.9941, 17 errors).

## Inference on your own image
Set `CKPT` to the checkpoint path (relative to where you run the code) and save your image as `leaf.jpg`.
```python
import torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms

CKPT  = "checkpoint3_results/checkpoints/E2_seed2026_best.pth"   # adapt the path
IMAGE = "leaf.jpg"

classes = ["Bacterial_spot","Early_blight","Late_blight","Leaf_Mold","Septoria_leaf_spot",
           "Spider_mites Two-spotted_spider_mite","Target_Spot",
           "Tomato_Yellow_Leaf_Curl_Virus","Tomato_mosaic_virus","healthy"]
model = models.mobilenet_v3_small()
model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 10)
model.load_state_dict(torch.load(CKPT, map_location="cpu"))
model.eval()
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
     transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])])
with torch.no_grad():
    p = model(tf(Image.open(IMAGE).convert("RGB")).unsqueeze(0)).softmax(1)[0]
print(classes[int(p.argmax())], float(p.max()))
```
Expected output: one line with the predicted class name and its confidence between 0 and 1.

## Main results (mean ± std, 3 seeds, 3,639 test images)
| Metric | E1 | E2 |
|---|---|---|
| Clean macro-F1 | 0.9953 ± 0.0008 | 0.9937 ± 0.0010 |
| Macro-F1 at brightness 0.50 and 1.50 | 0.8082 ± 0.0383 | 0.9824 ± 0.0020 |
| Macro-F1 at gamma 0.7 and 1.4 | 0.9872 ± 0.0014 | 0.9834 ± 0.0030 |

## Known restrictions
The dataset `leaf_id` was not used (possible same-leaf leakage); brightness changes are synthetic; the dataset revision is not pinned (see Data); results on other hardware may differ slightly.

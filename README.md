# Robust Plant Disease Classification under Illumination Changes

10-class tomato leaf classification with MobileNetV3-Small. E1 = flips only; E2 = flips + brightness 0.65–1.35.

## Setup
Open the notebook in Google Colab, choose **Runtime → Change runtime type → T4 GPU**.
Versions used: Python 3.13.18, CUDA 13.0, see `requirements.txt`.

## Data
`data.zip` from https://huggingface.co/datasets/mohanty/PlantVillage (CC BY-SA 3.0), downloaded by the notebook (about 2 GB, revision not pinned). Raw images are not included. Class mapping and split lists: `checkpoint3_results/manifests/`.

## Training and evaluation
**Runtime → Run all**: builds the splits (seed 2026), trains E1 and E2 with seeds 2026, 11, 23 (about 3 to 3.5 min per run), evaluates all conditions and creates `checkpoint3_results.zip`.

## Inference with the submitted checkpoint (no training)
```python
import torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms

classes = ["Bacterial_spot","Early_blight","Late_blight","Leaf_Mold","Septoria_leaf_spot",
           "Spider_mites Two-spotted_spider_mite","Target_Spot",
           "Tomato_Yellow_Leaf_Curl_Virus","Tomato_mosaic_virus","healthy"]
model = models.mobilenet_v3_small()
model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 10)
model.load_state_dict(torch.load("checkpoint3_results/checkpoints/E2_seed2026_best.pth", map_location="cpu"))
model.eval()
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
     transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])])
with torch.no_grad():
    p = model(tf(Image.open("leaf.jpg").convert("RGB")).unsqueeze(0)).softmax(1)[0]
print(classes[int(p.argmax())], float(p.max()))
```

## Main results (mean ± std, 3 seeds, 3,639 test images)
| Metric | E1 | E2 |
|---|---|---|
| Clean macro-F1 | 0.9953 ± 0.0008 | 0.9937 ± 0.0010 |
| Macro-F1 at brightness 0.50 and 1.50 | 0.8082 ± 0.0383 | 0.9824 ± 0.0020 |
| Macro-F1 at gamma 0.7 and 1.4 | 0.9872 ± 0.0014 | 0.9834 ± 0.0030 |

## Known restrictions
The dataset `leaf_id` was not used (possible same-leaf leakage); brightness changes are synthetic; results on other hardware may differ slightly.

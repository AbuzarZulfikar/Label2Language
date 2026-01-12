# YoloGen

**One command to train both YOLO detection + smart Vision-Language understanding**  
**No manual captions • No extra annotations needed**

Standard YOLO dataset → automatic VLM Q&A generation → fully trained hybrid system

## Real-World Applications

YOLO quickly detects objects → VLM provides detailed, structured insights:

| Industry / Use Case       | Example VLM Output (JSON)                                      |
|---------------------------|----------------------------------------------------------------|
| Manufacturing Defects     | `{"has_defect": true, "type": "scratch", "size_mm": 2.3}`     |
| Security Screening        | `{"weapon_detected": true, "type": "knife", "confidence": 0.94}` |
| Automotive Inspection     | `{"damage": true, "component": "hood", "severity": "minor"}`  |
| Medical Image Analysis    | `{"lesion_present": true, "type": "nodule", "size_mm": 5.8}`  |

## Why YOLO + VLM Makes Sense

| Approach            | Speed     | Intelligence | False Positive Rejection | Ready for Production |
|---------------------|-----------|--------------|---------------------------|----------------------|
| YOLO alone          | Extremely fast | Basic     | Limited                   | Decent               |
| Pure VLM            | Very slow | Outstanding  | Excellent                 | Rarely practical     |
| **YOLO + VLM**      | **Fast**  | **Outstanding** | **Outstanding**       | **Best compromise**  |

## Built With

- [Ultralytics YOLOv8 & YOLOv11](https://github.com/ultralytics/ultralytics)
- [Qwen2.5-VL / Qwen3-VL](https://huggingface.co/Qwen) (2B–8B models)
- PEFT + 4-bit QLoRA for memory-efficient fine-tuning

## Quick Start Guide

### 1. Install dependencies

```bash
pip install -r requirements.txt
```
### 2. Prepare dataset (classic YOLO format)
```
my_dataset/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── data.yaml
```
Example `data.yaml`:
```
path: ../my_dataset
train: images/train
val: images/val

names:
  0: defect
  1: normal_part
  2: foreign_object

```
### 3. Set up your configuration
```
cp configs/default.yaml configs/my_setup.yaml
```
Edit at minimum:
```
data: my_dataset/data.yaml
```

### 4. Launch full training
```
python train.py --config configs/my_setup.yaml
```

#### **What happens automatically:**

1. YOLO training
2. Red-box grounded VLM dataset creation
3. QLoRA fine-tuning of VLM
4. YOLO ONNX export
5. Training curves & sample predictions

### 5. Run inference
```
# Detection only
python predict.py --weights runs/detect/expXX/weights/best.pt --source test.jpg

# Detection + intelligent description
python predict.py --weights runs/detect/expXX/weights/best.pt --source test.jpg \
    --vlm --vlm-adapter runs/vlm/expXX/best
```
## Simple Python Usage
```python
from yologen import YOLOPredictor, VLMPredictor, HybridPredictor

# Pure detection
detector = YOLOPredictor("best.pt")
detections = detector("image.jpg")

# VLM on specific region
vlm = VLMPredictor("vlm_adapter/best")
result = vlm("image.jpg", bbox=[150, 320, 420, 580],
            question="Describe this region precisely in JSON")

# Recommended: full pipeline
system = HybridPredictor(
    yolo_weights="best.pt",
    vlm_adapter="vlm_adapter/best"
)

output = system.predict(
    "photo.jpg",
    vlm_question="Analyze the red-boxed area. Return structured JSON."
)
```
## Key Configuration Options

```bash
yolo:
  model: yolov8n.pt          # n/s/m/l/x variants
  epochs: 100
  imgsz: 640

vlm:
  enabled: true
  model: Qwen/Qwen3-VL-4B-Instruct   # 2B–8B recommended
  epochs: 3
  precision: 4bit
  max_samples: 10000

visual_grounding:
  box_color: [0, 0, 255]     # BGR red
  box_thickness: 4
  system_prompt: |
    You are a precise visual analysis assistant.
    Focus exclusively on content inside the red rectangle.
    Always respond in valid JSON format.
  ```

## Typical Output Structure
```
runs/exp_20260113_XXXX/
├── detect/
│   └── weights/
│       ├── best.pt
│       └── best.onnx
├── vlm/
│   └── best/               # LoRA adapter (~150–600 MB)
└── visualizations/
    ├── training_progress.png
    └── sample_predictions.jpg
```
## GPU Memory Guide (4-bit QLoRA)
```
Model.        | Task,Approx. VRAM
YOLO training | 5–14 GB
VLM 2B–3B.    | 14–20 GB
VLM 4B        | 19–24 GB
VLM 7B–8B     | 26–35 GB
```
**(RTX 4090 comfortably handles up to 7B with default settings)**.  
Happy building! 🚀

```
Just save this content as `README.md` and you're good to go!
```

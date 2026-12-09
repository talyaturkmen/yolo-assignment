# Construction-PPE Object Detection (YOLO11n)

Streamlit web application for detecting Personal Protective Equipment (PPE) on construction sites using a fine-tuned YOLO11 Nano (`yolo11n.pt`) model.

## Live Deployment & Model Weights
- **Live Application URL:** `<ADD_HUGGING_FACE_SPACE_URL>`
- **Fine-Tuned Weights (`best.pt`):** `<ADD_HUGGING_FACE_BEST_PT_URL>`

## Dataset & Model Attribution
- **Dataset:** [Ultralytics Construction-PPE Dataset](https://docs.ultralytics.com/datasets/detect/construction-ppe/) (License: CC BY 4.0)
- **Pretrained Model:** [Ultralytics YOLO11 Nano (`yolo11n.pt`)](https://docs.ultralytics.com/models/yolo11/) — [GitHub](https://github.com/ultralytics/ultralytics)

## Local Setup & Execution
1. Place the fine-tuned `best.pt` weights file in the project root directory.
2. Install dependencies and launch the app:
```bash
pip install -r requirements.txt
streamlit run app.py
```

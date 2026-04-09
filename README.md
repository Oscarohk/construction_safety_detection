# Construction Site Safety Detection System
<img width="2560" height="1302" alt="螢幕擷取畫面 (259)" src="https://github.com/user-attachments/assets/1b59fdf8-6578-40e1-84fe-4e0175c01098" />


### Overview
A construction site safety detection system which aims to ensure safety helmet and safety vest is correctly equipped, and to check whether there are smoking happened in the construction site to prevent possible fire hazard and hence causalty.

The demo for the system is implemented using Streamlit so as to provide a simple and interactive user interface. The model for the system is developed and trained using YOLOv8-Nano pretrained weights. The dataset is collected from Kaggle, an open source dataset platform.

### Quick Start

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the Streamlit app:
```bash
streamlit run app.py
```

3. Open your browser and navigate to `http://localhost:8501`

### Project Structure
```
construction_safety_detection/
├── app.py                          # Streamlit application
├── runs
│   └── detect
│       ├── train                   # Training results
│       │   └── weights
        │       └── best.pt         # Trained YOLOv8 model weights
│       └── val                     # Testing results
├── requirements.txt                # Python dependencies
├── data/
    └── data.yaml                   # YOLOv8 format training metadata file
├── train.py                        # Model training scripts
├── utils.ipynb                     # Utility programs and trials zone
├── yolov8n.pt                      # YOLOv8-Nano pretrained weights
└── README.md                       # This file
```

### Dataset
The dataset is sourced from Kaggle and contains images with annotations for:
- Safety helmets
- Safety vests
- Smoking detection

### Model
- Architecture: YOLOv8-Nano (pretrained on COCO)
- Input size: 640x640
- Classes: Helmet, Vest, Person, Smoking

### Training
The model was fine-tuned on the construction safety dataset with the following parameters:
- Epochs: 150
- Batch size: 8
- Image size: 640
- Optimizer: AdamW

### Evaluation
The model performance is evaluated using standard object detection metrics:

- **mAP (mean Average Precision)**: Measures overall detection accuracy across all classes
- **Precision**: Ratio of true positive detections to total detections
- **Recall**: Ratio of true positive detections to total ground truth objects
- **F1-Score**: Harmonic mean of precision and recall

| Class    | Precision | Recall | mAP50 |
|----------|-----------|--------|-------|
| Helmet   |   0.935   | 0.816  | 0.883 |
| Vest     |   0.895   | 0.883  | 0.918 |
| Person   |   0.846   | 0.75   | 0.802 |
| Smoking  |   0.861   | 0.785  | 0.836 |
| **Overall** | **0.884** | **0.809** | **0.86** |

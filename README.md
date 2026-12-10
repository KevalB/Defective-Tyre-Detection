# Defective Tyre Detection

Deep learning project that classifies tyre images as **perfect** or **defective** to automate tyre inspection and improve road safety. Two approaches are compared: a custom CNN built from scratch and a fine-tuned **MobileNetV2** using transfer learning.

📄 [Research paper (PDF)](docs/Defective_Tyre_Detection_Paper.pdf)

## Results

| Model | Accuracy | Precision (Defective) | Recall (Defective) | F1 (Defective) | Precision (Perfect) | Recall (Perfect) | F1 (Perfect) |
|---|---|---|---|---|---|---|---|
| Custom CNN | 92.3% | 0.90 | 0.92 | 0.91 | 0.94 | 0.93 | 0.93 |
| **MobileNetV2 (fine-tuned)** | **95.0%** | 0.98 | 0.90 | 0.94 | 0.91 | 0.97 | 0.94 |

MobileNetV2 reached 96.32% validation accuracy and trained about 30% faster than the custom CNN, which makes it the better fit for real-time inspection.

## Approach

**Custom CNN**
- 5 convolutional layers (32 → 64 → 128 → 256 → 256 filters, 3×3), each with batch normalisation, ReLU and 2×2 max-pooling
- Dense layers of 512 and 128 units with 0.5 dropout, softmax output
- Adam (lr 0.001), batch size 32, up to 50 epochs with early stopping

**Transfer learning with MobileNetV2**
- ImageNet-pretrained MobileNetV2 base, without the top layers
- Global average pooling → Dense 256 → Dense 128 → sigmoid output
- Stage 1: base frozen, 8 epochs at lr 0.001
- Stage 2: last 20 layers unfrozen, fine-tuned at lr 0.0001
- Binary cross-entropy, early stopping (patience 3)

**Preprocessing:** images resized to 224×224, scaled to [0, 1], augmented with random rotation, horizontal flips and brightness changes. Unit tests check the preprocessing and prediction pipeline.

## Dataset

4,756 tyre images from [Roboflow – Tyre Quality](https://universe.roboflow.com/dhruti/tyre-quality-zoog0) (CC BY 4.0), labelled `perfect` / `defective`.

The dataset is **not included** in this repo because of its size. Download it from Roboflow and place it like this:

```
dataset/
├── train/{defective,perfect}/
├── valid/{defective,perfect}/
└── test/{defective,perfect}/
```

## Repository structure

```
├── NoteBook.ipynb        # Full pipeline: data loading, both models, training, evaluation, unit tests
├── train_model.py        # Training script
├── app.py                # Desktop app (Tkinter) to classify a tyre image
├── tyrequalityapp.py     # Alternative simple Tkinter app
├── gui_testing/
│   ├── model.keras       # Final trained model (val accuracy 95.1%)
│   ├── app.py
│   └── *.jpg             # Sample perfect / defective tyre images to try
├── docs/                 # Research paper
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/KevalB/Defective-Tyre-Detection.git
cd Defective-Tyre-Detection
pip install -r requirements.txt
python app.py
```

Pick one of the sample images in `gui_testing/` to see a prediction. To retrain, download the dataset (see above) and run `NoteBook.ipynb` or `train_model.py`.

**Tech:** Python, TensorFlow / Keras, NumPy, scikit-learn, Matplotlib, Tkinter; trained on Google Colab (Tesla T4).

## Author

**Keval Behera** — Information & Communication Technology, Marwadi University, Rajkot

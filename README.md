# Glasses vs No Glasses - CNN Classifier

A beginner-friendly Convolutional Neural Network (CNN) that detects whether a person is wearing glasses or not. Train on your image dataset, then predict in real-time using your webcam!

## 📁 Folder Structure

Make sure your images are organized like this:

```
Images/
├── glasses/        ← Photos of people WITH glasses
├── no_glasses/     ← Photos of people WITHOUT glasses
├── train_model.py
├── predict_webcam.py
└── requirements.txt
```

## 🚀 Quick Start

### Step 1: Install Dependencies

Open a terminal in the `Images` folder and run:

```bash
pip install -r requirements.txt
```

### Step 2: Train the Model
cd 
```bash
python train_model.py
```

- This loads images from `glasses/` and `no_glasses/` folders
- Trains a CNN for about 10 epochs
- Saves the model as `glasses_model.keras`
- **Takes 5-15 minutes** depending on your computer

### Step 3: Run Real-Time Prediction

```bash
python predict_webcam.py
```

- Opens your webcam
- Auto-detects your face
- Shows prediction: **glasses** or **no_glasses** with confidence %
- Press **Q** to quit

## ⚙️ Customization

Edit these in `train_model.py` if needed:

| Setting | Default | Description |
|---------|---------|-------------|
| `IMAGE_SIZE` | 128×128 | Resize images (smaller = faster training) |
| `EPOCHS` | 10 | More epochs = longer training, often better accuracy |
| `BATCH_SIZE` | 32 | Lower if you get "out of memory" errors |

## 📚 How It Works

1. **Training**: The CNN learns features (edges, shapes, reflections) that distinguish glasses from no glasses
2. **Webcam**: Face detection finds your face → crops it → CNN predicts glasses/no glasses

## ❓ Troubleshooting

- **"Model not found"** → Run `train_model.py` first
- **Webcam not opening** → Check if another app is using the camera
- **Out of memory** → Reduce `BATCH_SIZE` to 16 in `train_model.py`
- **Low accuracy** → Add more training images or increase `EPOCHS`




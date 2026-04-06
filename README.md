#  CropScan — AI-Powered Plant Disease Detection

> A real-time Android application that uses deep learning to detect plant diseases from live camera feed, providing instant diagnosis and treatment recommendations — fully offline.

---

##  Table of Contents

- [Overview](#overview)
- [Demo](#demo)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Step 1: Train the Model (Google Colab)](#step-1-train-the-model-google-colab)
  - [Step 2: Set Up Android Studio](#step-2-set-up-android-studio)
  - [Step 3: Run the App](#step-3-run-the-app)
- [How It Works](#how-it-works)
- [Supported Diseases](#supported-diseases)
- [Hackathon](#hackathon)
- [Author](#author)

---

## Overview

Plant diseases destroy up to **40% of global crops** annually, costing farmers billions in losses. In developing regions, farmers often lack access to agronomists or reliable internet connectivity to diagnose crop problems in time.

**CropScan** solves this by putting an AI agronomist in every farmer's pocket. Point your phone camera at any plant leaf — the app identifies the disease within one second and tells you exactly what to do, no internet required.

Built for the **Predict4Good Hackathon**, this project demonstrates an end-to-end machine learning pipeline: from data preparation and model training in the cloud, to a fully optimized, offline-capable Android application.

---

## Demo

**How to use the app:**
1. Open CropScan on your Android phone
2. Point the camera at a plant leaf
3. Hold steady for 1–2 seconds
4. Read the diagnosis and treatment tip at the bottom of the screen

The app classifies in real time, 2 frames per second, and displays:
- Plant name and disease name
- Confidence percentage (color-coded green/orange/red)
- Specific treatment recommendation

---

## Features

- **Real-time detection** — live camera inference at 2fps using CameraX
- **38 disease classes** — covers tomato, potato, pepper, apple, corn, grape, and more
- **Fully offline** — no internet required after installation, critical for rural use
- **Confidence scoring** — color-coded confidence indicator (green ≥80%, orange ≥50%, red <50%)
- **Treatment advice** — actionable recommendations for each detected disease
- **Lightweight** — ~4MB model size, runs on any Android phone (API 24+)
- **Fast inference** — sub-second prediction on mid-range devices

---

## Tech Stack

| Layer | Technology |
|---|---|
| Model training | Python, TensorFlow 2.x, Keras |
| Base model | MobileNetV2 (ImageNet pretrained) |
| Training environment | Google Colab (free T4 GPU) |
| Model export | TensorFlow Lite (INT8 quantization) |
| Android language | Kotlin |
| Camera | CameraX |
| ML inference | TensorFlow Lite Android runtime |
| UI | ConstraintLayout, LinearLayout |
| Min Android version | API 24 (Android 7.0) |

---

## Dataset

**PlantVillage Dataset** — available on [Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease)

| Property | Value |
|---|---|
| Total images | 54,000+ |
| Number of classes | 38 |
| Image format | JPG, RGB |
| Input resolution | 224 × 224 px |
| Plants covered | Tomato, Potato, Pepper, Apple, Corn, Grape, Orange, Peach, Strawberry, Squash, Raspberry, Soybean, Cherry |

The dataset includes both healthy and diseased leaf images for each plant species. Images were collected under controlled lighting conditions to ensure consistent quality.

---

## Model Architecture

CropScan uses **MobileNetV2** as a backbone with a custom classification head, trained in two phases:

### Phase 1 — Transfer Learning (Head Only)
- MobileNetV2 base frozen (ImageNet weights)
- Custom head: `GlobalAveragePooling2D → BatchNorm → Dense(256, ReLU) → Dropout(0.4) → Dense(38, Softmax)`
- Optimizer: Adam (lr=1e-3)
- Epochs: up to 10 with early stopping
- Data augmentation: horizontal flip, rotation ±15°, zoom ±10%, brightness ±20%

### Phase 2 — Fine-tuning (Top 40 Layers)
- Top 40 layers of MobileNetV2 unfrozen
- Optimizer: Adam (lr=1e-5) — much lower learning rate to avoid destroying pretrained weights
- Epochs: up to 15 with early stopping and ReduceLROnPlateau

### Model Export
- Converted to TensorFlow Lite with **INT8 post-training quantization**
- Quantization calibrated on 200 representative training samples
- Final model size: ~4MB
- Input: `[1, 224, 224, 3]` uint8
- Output: `[1, 38]` uint8 (dequantized to float probabilities)

### Performance
| Metric | Value |
|---|---|
| Validation accuracy | ~93–96% |
| Model size (TFLite INT8) | ~4 MB |
| Inference time (mid-range phone) | <500ms |

---

## Project Structure

```
CropScan/
├── app/
│   ├── build.gradle.kts                    # App dependencies and build config
│   └── src/main/
│       ├── AndroidManifest.xml             # Camera permission declaration
│       ├── assets/
│       │   ├── cropscan.tflite             # Trained TFLite model (generate via Colab)
│       │   └── labels.txt                  # 38 class names, one per line
│       ├── java/com/duc_nghiem/cropscan/
│       │   ├── MainActivity.kt             # Camera setup, UI, inference trigger
│       │   └── PlantClassifier.kt          # TFLite inference engine
│       └── res/
│           └── layout/
│               └── activity_main.xml       # App UI layout
├── build.gradle.kts                        # Root build config
├── settings.gradle.kts                     # Project settings
└── README.md
```

> **Note:** `cropscan.tflite` is not included in this repository due to file size. Generate it using the Colab notebook in Step 1 below.

---

## Getting Started

### Prerequisites

| Tool | Purpose | Download |
|---|---|---|
| Google Account | Access Google Colab (free) | [colab.research.google.com](https://colab.research.google.com) |
| Kaggle Account | Download dataset | [kaggle.com](https://www.kaggle.com) |
| Android Studio | Build and run the app | [developer.android.com/studio](https://developer.android.com/studio) |
| Android device or emulator | API 24+ | — |

---

### Step 1: Train the Model (Google Colab)

#### 1.1 Get your Kaggle API key
1. Go to [kaggle.com](https://www.kaggle.com) → click your profile → **Settings**
2. Scroll to **API** section → click **Create New Token**
3. This downloads a `kaggle.json` file — keep it handy

#### 1.2 Open Google Colab
1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Create a new notebook
3. Go to **Runtime → Change runtime type → T4 GPU** (important — training is 10× faster)

#### 1.3 Run each cell in order

**Cell 1 — Install Kaggle and download dataset**
```python
!pip install kaggle -q
from google.colab import files
files.upload()  # upload your kaggle.json here
!mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
!kaggle datasets download -d emmarex/plantdisease -p /content --unzip
print('Done.')
```

**Cell 2 — Explore the dataset**
```python
import pathlib
DATA_DIR = pathlib.Path('/content/PlantVillage')
classes = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir()])
print(f'{len(classes)} classes found')
for i, c in enumerate(classes):
    n = len(list((DATA_DIR/c).glob('*')))
    print(f'{i:>2}. {c:<50} {n} images')
```

**Cell 3 — Data pipeline**
```python
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE, BATCH_SIZE = 224, 32
train_gen = ImageDataGenerator(
    rescale=1./255, validation_split=0.2,
    horizontal_flip=True, rotation_range=15,
    zoom_range=0.1, brightness_range=[0.8, 1.2],
)
val_gen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
train_ds = train_gen.flow_from_directory(DATA_DIR, target_size=(224,224),
    batch_size=BATCH_SIZE, subset='training', seed=42)
val_ds = val_gen.flow_from_directory(DATA_DIR, target_size=(224,224),
    batch_size=BATCH_SIZE, subset='validation', seed=42)
NUM_CLASSES = train_ds.num_classes
CLASS_NAMES = list(train_ds.class_indices.keys())
print(f'{NUM_CLASSES} classes | {len(train_ds)} train batches')
```

**Cell 4 — Build model**
```python
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2

base = MobileNetV2(input_shape=(224,224,3), include_top=False, weights='imagenet')
base.trainable = False
inputs = tf.keras.Input(shape=(224,224,3))
x = base(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
model = Model(inputs, outputs)
model.summary()
```

**Cell 5 — Phase 1 training**
```python
cb = [
    tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, verbose=1),
]
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_ds, validation_data=val_ds, epochs=10, callbacks=cb)
```

**Cell 6 — Phase 2 fine-tuning**
```python
base.trainable = True
for layer in base.layers[:-40]:
    layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_ds, validation_data=val_ds, epochs=15, callbacks=cb)
```

**Cell 7 — Export to TFLite**
```python
import json, numpy as np

with open('/content/labels.txt', 'w') as f:
    f.write('\n'.join(CLASS_NAMES))

def representative_dataset():
    count = 0
    for images, _ in train_ds:
        for img in images:
            yield [img[np.newaxis, ...].astype('float32')]
            count += 1
            if count >= 200:
                return

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type  = tf.uint8
converter.inference_output_type = tf.uint8
tflite_model = converter.convert()

with open('/content/cropscan.tflite', 'wb') as f:
    f.write(tflite_model)
print(f'Model size: {len(tflite_model)/1024/1024:.2f} MB')
```

**Cell 8 — Download output files**
```python
from google.colab import files
files.download('/content/cropscan.tflite')
files.download('/content/labels.txt')
```

> Training takes approximately **60–90 minutes** on a free Colab T4 GPU.

---

### Step 2: Set Up Android Studio

#### 2.1 Open the project
1. Open Android Studio
2. **File → Open** → select the `CropScan` folder
3. Wait for Gradle sync to complete

#### 2.2 Add the model files
1. In the left panel, right-click on `app` → **New → Directory** → type `src/main/assets`
2. Copy `cropscan.tflite` and `labels.txt` (downloaded from Colab) into the `assets/` folder

#### 2.3 Verify project structure
Make sure your project looks like this:
```
app/src/main/
├── assets/
│   ├── cropscan.tflite   
│   └── labels.txt        
├── java/com/duc_nghiem/cropscan/
│   ├── MainActivity.kt   
│   └── PlantClassifier.kt 
└── res/layout/
    └── activity_main.xml 
```

---

### Step 3: Run the App

#### Option A — Real Android phone (recommended for demo)
1. On your phone: **Settings → About Phone** → tap **Build Number 7 times** to enable Developer Mode
2. **Settings → Developer Options → enable USB Debugging**
3. Connect phone via USB → tap **Allow** on the popup
4. Select your phone from the device dropdown in Android Studio
5. Click the green **Run ▶** button

#### Option B — Emulator
1. In Android Studio → **Device Manager → Create Device**
2. Select **Pixel 6** → download **API 34** system image → Finish
3. Start the emulator
4. To use your laptop webcam: click **...** on the emulator → **Camera** → set Back Camera to **Webcam0**
5. Click **Run ▶**

---

## How It Works

```
Camera Frame (224×224 px)
        ↓
  Pixel extraction
        ↓
  INT8 Quantization
  (normalize + scale)
        ↓
  TFLite Interpreter
  (MobileNetV2 model)
        ↓
  Output: [38 scores]
        ↓
  Dequantize scores
        ↓
  Top prediction → label lookup
        ↓
  Display: Disease name + Confidence % + Treatment tip
```

The `PlantClassifier.kt` class handles the full inference pipeline:
- Loads `cropscan.tflite` from assets using memory-mapped file I/O
- Reads quantization parameters (scale + zero point) from the model at runtime
- Converts each camera frame bitmap to a quantized `ByteBuffer`
- Runs inference and dequantizes the output scores
- Returns top 3 predictions sorted by confidence

---

## Supported Diseases

The model recognizes 38 classes across 14 plant species:

| Plant | Conditions Detected |
|---|---|
| Tomato | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy |
| Potato | Early Blight, Late Blight, Healthy |
| Pepper | Bacterial Spot, Healthy |
| Apple | Apple Scab, Black Rot, Cedar Apple Rust, Healthy |
| Corn | Cercospora Leaf Spot, Common Rust, Northern Leaf Blight, Healthy |
| Grape | Black Rot, Esca, Leaf Blight, Healthy |
| Peach | Bacterial Spot, Healthy |
| Strawberry | Leaf Scorch, Healthy |
| Squash | Powdery Mildew |
| Orange | Haunglongbing (Citrus Greening) |
| Soybean | Healthy |
| Raspberry | Healthy |
| Cherry | Powdery Mildew, Healthy |

---

## Hackathon

This project was built for the **Predict4Good Hackathon** — a beginner-friendly hackathon focused on building predictive or data-driven solutions that improve daily life and contribute to social good.

**Problem addressed:** Plant diseases destroy up to 40% of global crops annually. Farmers in rural areas lack access to quick, affordable diagnosis tools.

**Solution:** An offline-capable Android app that diagnoses plant diseases in real time using on-device AI — no internet, no agronomist, no cost.

**Impact:** Deployable on any Android phone (API 24+), making it accessible to the 3.6 billion smartphone users in developing agricultural regions.

---

## Author

**Nghiem Ngoc Duc**
Undergraduate Student — Data Science / AI / ML

- GitHub: [@NghiemNgocDuc](https://github.com/NghiemNgocDuc)
- Email: nghiemngocduc7@gmail.com

---

*Built with TensorFlow, Kotlin, and a lot of debugging.*

# 🎯 Real-Time Emotion Detection Benchmarking System

A real-time benchmarking system designed to evaluate deep learning models **before and after applying structured pruning** (channel and filter pruning). This tool enables developers and researchers to **visualize**, **compare**, and **record** key performance metrics such as **processing time**, **memory usage**, and **FPS (frames per second)**.

## ![Emotion Detection Example](./image/image_1.jpg)

##-----------------------------------------------------------------------------------------------

## for access the structure pruning model access drive below:

🔗 Download pretrained model : https://drive.google.com/drive/folders/1f2G1sQwcCiq_CtYttNH8VvQs_eMevixR?usp=sharing

"there's I've include 3 model that is : base model (vgg16 without pruning), pruning model with filter pruning, and pruning model with channel pruning"

##-----------------------------------------------------------------------------------------------

## 1. For Access training code (vgg 16) :

[kaggle] resnet50 training and optuna implementation : https://www.kaggle.com/code/davidvincentg68/bayesianresnet50
note : version 5 = training , version 2 = optuna optimization implementation

## 2. For Access training code (resnet 50) :

[kaggle] resnet50 training and optuna implementation : https://www.kaggle.com/code/davidvincentg68/bayesianresnet50
note : version 5 = training , version 2 = optuna optimization implementation

## 3. after the team got that vgg 16 has better accuracy, so for pruning implementation the team use vgg16-pretrain. with code can access below

## 4. For Access filter pruning :

[kaggle] filter pruning : https://www.kaggle.com/code/dediandre/pruning

## 5. For Access Channel pruning:

[kaggle] channel pruning : https://www.kaggle.com/code/dedipanggabean/channel-fine-tune

##-----------------------------------------------------------------------------------------------

## 🚀 Purpose

The goal of this project is to **assist in measuring and comparing model performance** (e.g., `VGG16`, `ResNet50`) **before and after structured pruning**. This is especially useful when optimizing models for **deployment in real-time environments** where latency and memory constraints matter.

---

## 🧠 Features

- ✅ Real-time **emotion detection** using Keras or TFLite models
- ✅ Compatible with structured pruning techniques (channel & filter pruning)
- ✅ **Live performance metrics**:
  - Frame Processing Time
  - Frames Per Second (FPS)
  - Memory Usage (MB)
- ✅ Option to use Haar Cascade for face detection
- ✅ Auto-records performance into `.csv` logs
- ✅ GPU-aware, and supports mixed-precision (float16)

---

## 📸 Sample Output

> Example output showing bounding boxes, emotion labels, and performance metrics overlay.

![Sample Detection](./image/image_1.jpg)
![Sample Detection](./image/image_2.jpg)
![Sample Detection](./image/image_3.jpg)
![Sample Detection](./image/image_4.jpg)
![Sample Detection](./image/image_5.jpg)
![Sample after close program :](./image/agtercloseprogram.jpg)

---

## 🧪 How It Works

1. Model Initialization: Loads Keras or TFLite model, detects GPU & enables optimizations.
2. Real-Time Detection: Captures video frames, detects faces, predicts emotions.
3. Performance Tracking:
   🧠 Processing Time per Frame
   🧮 FPS computation every second
   📊 Memory usage every 2 seconds
4. Overlay and Output: Draws emotions, FPS, memory, and processing time on-screen.
5. Result Logging: Automatically saves all metrics to CSV with timestamp and model name.

## ▶️ How to Run

--> python main.py ./final_model/your_model_name.keras

Or with a .tflite model:
--> python main.py ./final_model/your_model_name.tflite

## 🧑‍💻 Author

Created by TA 2024/2025-11


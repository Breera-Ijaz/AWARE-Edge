# AWARE-Edge

Adaptive Resource-Aware Artificial Intelligence

Namal University - AI Semester Project

## Contributors
- Breera Ijaz
- Khadija-tul-Kubra

## Features
- Handwritten Digit Classification using CNN
- General Object Classification using MobileNetV2 and ResNet50
- Hill Climbing threshold optimization
- Adaptive Model Switching
- CPU and RAM monitoring

## Digit Classification Results
- Lightweight accuracy: 88.61%
- Heavyweight accuracy: 96.11%
- Adaptive accuracy: 95%
- Heavyweight calls avoided: 80.56%

## Windows Setup (PowerShell)

python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt

python -m venv .object_venv
& .\.object_venv\Scripts\python.exe -m pip install -r requirements-object.txt

& .\.object_venv\Scripts\python.exe combined_dashboard.py

Open http://127.0.0.1:8003

Object models are pretrained and download their weights on first use.
The reported accuracy results apply only to digit classification.

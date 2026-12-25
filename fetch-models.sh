#!/bin/bash
# Downloads the two models from OpenCV Zoo and frees YuNet's input size. Needs: python3-onnx (or pip install onnx)
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p models; Z=https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models
get(){ [ -s "$3" ] || curl -fL -o "$3" "$2"; echo "$1  $3" | sha256sum -c; }
get 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 $Z/face_detection_yunet/face_detection_yunet_2023mar.onnx models/yunet.onnx
get 0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79 $Z/face_recognition_sface/face_recognition_sface_2021dec.onnx models/sface.onnx
python3 eval/make_dynamic.py models/yunet.onnx models/yunet-dynamic.onnx

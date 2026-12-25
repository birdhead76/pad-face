#!/bin/bash
# On the tablet, in this folder, after build.sh and fetch-models.sh:  sudo ./install.sh
# Does not touch PAM. Try "sudo pad-face enroll 12" and "sudo pad-face verify" first, then see gdm-password.snippet.
set -euo pipefail
cd "$(dirname "$0")"
apt-get install -y libonnxruntime1.23 gstreamer1.0-libcamera gstreamer1.0-gl gstreamer1.0-plugins-base
install -Dm755 out/pad-face /usr/local/bin/pad-face
install -Dm644 -t /usr/local/share/pad-face models/yunet-dynamic.onnx models/sface.onnx
[ -e /etc/pad-face.conf ] || install -m644 pad-face.conf /etc/pad-face.conf
install -Dm755 -t /etc/security pad-face-unlock-gate pad-face-keep-looking
echo "installed. Next: sudo pad-face enroll 12"

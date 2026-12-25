#!/bin/bash
# arm64 빌드는 서버에서 한다. base.tar(빌드 환경)는 처음 한 번만 만든다.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); M=http://ports.ubuntu.com/ubuntu-ports; W=$(mktemp -d /var/tmp/pf.XXXX); chmod 777 $W
trap 'mmdebstrap --unshare-helper rm -rf $W/root || true; rm -rf $W' EXIT
if [ ! -s "$H/base.tar" ]; then
 mmdebstrap --mode=unshare --arch=arm64 --variant=minbase --format=tar --keyring=/usr/share/keyrings/ubuntu-archive-keyring.gpg \
 --include=g++,libc6-dev,pkgconf,libgstreamer1.0-dev,libgstreamer-plugins-base1.0-dev,libonnxruntime-dev \
 resolute $W/base.tar "deb $M resolute main universe" "deb $M resolute-updates main universe" "deb $M resolute-security main universe"
 cp $W/base.tar "$H/base.tar"
fi
cp "$H/src/pad-face.cpp" $W/; cp "$H/base.tar" $W/base2.tar; chmod 644 $W/*.tar $W/pad-face.cpp
mmdebstrap --unshare-helper sh -ec "mkdir $W/root; tar -C $W/root --exclude='./dev/*' -xf $W/base2.tar; cp $W/pad-face.cpp $W/root/; touch $W/root/dev/null; mount --bind /dev/null $W/root/dev/null; chroot $W/root sh -ec 'cd /; g++ -std=c++20 -O3 -Wall -Wextra pad-face.cpp -o pad-face \$(pkg-config --cflags --libs gstreamer-app-1.0 libonnxruntime) -pthread; strip pad-face'; cp $W/root/pad-face $W/pad-face; chmod 755 $W/pad-face"
mkdir -p "$H/out"; cp $W/pad-face "$H/out/pad-face"; file "$H/out/pad-face"; echo DONE

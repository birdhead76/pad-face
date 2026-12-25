# pad-face

**Phone-like face unlock for a Linux tablet: about one second from locked screen to desktop.**
Built for [PadTop](https://github.com/birdhead76/padtop) (Lenovo TB371FC, Snapdragon 870, Ubuntu 26.04).

[한국어 설명](README.ko.md)

> **It cannot tell a photo from a real face.** Someone holding your photo may unlock the screen. Use it only where convenience matters more than that. Keep the password: the example configuration uses the face only to unlock an already logged-in session, never for the first login or `sudo`.

- 640x480 camera stream through GStreamer, shrunk on the GPU
- YuNet finds the face, SFace recognises it. The tablet may be held in any of four directions
- Measured on the lock screen: usually 0.8 to 0.95 s, slowest 1.7 s
- It does not work in the dark
- Only numbers are stored (128 per picture, readable by root), not photos

```
pad-face enroll 12      # register your face
pad-face verify         # exit code 0 when it is you
pad-face watch 10       # show scores
```

## Install

1. On a PC (x86-64, mmdebstrap and qemu-user-static): `./build.sh` and `./fetch-models.sh`
2. Copy the folder to the tablet and run `sudo ./install.sh`
3. `sudo pad-face enroll 12`, then `sudo pad-face verify`
4. Only when that works: put the three lines of `gdm-password.snippet` into `/etc/pam.d/gdm-password`, above `@include common-auth`. Keep a copy of the file and a root shell open until you have tested it

On another device, change `camera=` in `/etc/pad-face.conf` (`cam -l` lists the names).

## Built on

[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT) and [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) (Apache-2.0) from OpenCV Zoo, downloaded and not included; GStreamer, libcamera, ONNX Runtime. [Biopass](https://github.com/TickLabVN/biopass) was tried first and showed us how the PAM part should behave. Accuracy was measured with the LFW face set.

## License

**MIT License** ([LICENSE](LICENSE)). The downloaded models keep their own licenses.

Made by birdhead76 together with Claude AI agent.

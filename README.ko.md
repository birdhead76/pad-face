# pad-face

휴대폰처럼 빨리 풀리는 얼굴 잠금 해제. TB371FC(Snapdragon 870, 메인라인 리눅스)에서 만들었다.

```
libcamerasrc 640x480 30fps ─┬─ GPU에서 4x4 평균 → 160x120 ─ YuNet(얼굴 찾기)
                            └─ 640x480에서 얼굴 부분만 → YuNet(눈·코·입 위치) → SFace(본인 확인)
```

- 명령: `pad-face verify | enroll [장수] | import 사진들 | watch [초] | embed 사진 | strangers 파일`
- 설정 `/etc/pad-face.conf`, 등록 정보 `/var/lib/pad-face/<uid>.faces`(root만 읽음, 사진이 아니라 숫자 128개씩), 기록 `journalctl -t pad-face`
- 빌드: `./build.sh`(서버에서 arm64로). 모델: YuNet(MIT), SFace(Apache-2.0), `models/`에 라이선스 포함
- 못 알아본 뒤 비밀번호 칸이 떠 있는 동안 30초 더 보는 것은 `pad-face-keep-looking`이 한다(PAM 설정 예는 `gdm-password.snippet`)
- **사진 구별 기능이 없다.** 본인 사진으로 풀릴 수 있다.

## 측정 (2026-12-25)

- 패드: 모델과 카메라 준비 약 0.2초, 실제 잠금 화면에서 0.8~0.9초에 풀림. 얼굴이 없을 때는 네 방향을 모두 보느라 초당 약 11장
- 축소를 GPU로 하나 CPU로 하나 속도는 비슷했다(1.5초에 43장, 45장). GPU 결과와 CPU 결과의 차이는 255 중 0.26
- LFW 6,000쌍(얼굴 너비 120px): 640 그대로 98.98%, 160x120+재확인 98.90%, 128x96+재확인 98.86%. 얼굴 70px이면 128x96은 11%를 못 찾고 160x120은 2%를 못 찾음. 점만 뽑으면(평균 대신) 어두울 때 17%를 못 찾음
- 등록한 23장에 LFW 5,748명을 대 봄: 0.45 이상 0명, 0.38 이상 0.07%

## 라이선스

**MIT License**([LICENSE](LICENSE)). 내려받는 모델은 각자의 라이선스를 따릅니다. birdhead76과 Claude AI agent가 함께 만들었습니다.

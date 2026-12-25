#!/bin/bash
# 시험 창용 임시 도우미(root). verify와 enroll만 받는다. 시험이 끝나면 끈다: systemctl stop pad-face-test
D=/run/pad-face-test; rm -rf $D; mkdir -m 750 $D; chgrp pad $D; mkfifo -m 660 $D/cmd $D/out; chgrp pad $D/cmd $D/out
trap 'rm -rf $D' EXIT
while read -r c < $D/cmd; do
 case "$c" in verify) o=;; enroll) o=8;; *) continue;; esac
 m=$(PAM_USER=pad /usr/local/bin/pad-face $c $o 2>/dev/null); r=$?
 echo "$r $(echo "$m" | tail -1)" > $D/out
done

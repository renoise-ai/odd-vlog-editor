#!/bin/bash
# 装「看懂画面」用的识别环境（只装一次，约 1.5GB）：
#   开放词表物体检测 YOLO-World（按文字找任意物体：红绿灯、奶茶杯、路牌……）
#   SAM 2.1 视频分割（逐帧抠出物体轮廓并跟住）
#   Depth Anything V2（估计前后层次，做「字被树干挡住」）
# 环境和模型都放在 ~/.cache/odd-vlog/，不影响系统 Python。
set -e
if [ "$(uname -s)" = Darwin ] && command -v swiftc >/dev/null; then
  scripts="$(cd "$(dirname "$0")" && pwd)"
  mkdir -p "$scripts/bin"
  swiftc -O "$scripts/vision/odd_vision.swift" -o "$scripts/bin/odd_vision"
fi
ROOT="$HOME/.cache/odd-vlog"
VENV="$ROOT/venv"
mkdir -p "$ROOT/models"
if ! command -v uv >/dev/null 2>&1; then
  if [ -n "$VIRTUAL_ENV" ]; then
    python3 -m pip install uv
  else
    python3 -m pip install --user uv
  fi
  export PATH="$HOME/.local/bin:$PATH"
fi
[ -x "$VENV/bin/python" ] || uv venv -q --python 3.12 "$VENV"
uv pip install -q --python "$VENV/bin/python" ultralytics "git+https://github.com/ultralytics/CLIP.git" transformers pillow opencv-python-headless numpy
"$VENV/bin/python" "$(dirname "$0")/perceive.py" warmup
echo "识别环境就绪：$VENV"

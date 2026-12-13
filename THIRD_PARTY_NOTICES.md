# 第三方声明 · Third-party notices

[MIT](LICENSE) 仅覆盖本项目代码及用代码绘制的素材。第三方文件及运行时安装的项目各自适用原许可。

## 随仓库分发

### 歌曲和歌词 · Songs and lyrics

`songs/` 中的歌曲和歌词归各自权利人所有，仅供个人、非商业模板使用，不在 MIT 许可范围内。权利人提出要求后，我们会移除相应内容。移除整个目录后仍可使用代码和模板。外部链接或自行提供的音乐也需要相应授权。

Songs and lyrics in `songs/` belong to their respective rights holders. They are included only for personal, non-commercial template use, are excluded from the MIT license and will be removed on request.

### 字体 · Fonts

以下字体随 `assets/fonts/` 分发，均采用 SIL Open Font License 1.1。各字体的版权声明和许可全文随文件保留。

| 字体文件 | 许可原文 |
|---|---|
| MaShanZheng-Regular.ttf | [OFL.txt](assets/fonts/OFL.txt) |
| YujiBoku-Regular.ttf | [YujiBoku-OFL.txt](assets/fonts/YujiBoku-OFL.txt) |
| ZCOOLKuaiLe-Regular.ttf | [ZCOOLKuaiLe-OFL.txt](assets/fonts/ZCOOLKuaiLe-OFL.txt) |
| ZCOOLQingKeHuangYou-Regular.ttf | [ZCOOLQingKeHuangYou-OFL.txt](assets/fonts/ZCOOLQingKeHuangYou-OFL.txt) |
| ZhiMangXing-Regular.ttf | [ZhiMangXing-OFL.txt](assets/fonts/ZhiMangXing-OFL.txt) |

## 安装和首次运行时获取，不随仓库分发

### scripts/setup_vision.sh 和 perceive.py

安装脚本用独立环境安装识别工具，随后运行 warmup 获取权重。模型、加载模型的软件和软件包内附的第三方组件可能适用不同许可证。下列链接指向对应项目或许可原文。

| 项目 | 用途 | 许可 |
|---|---|---|
| [uv](https://github.com/astral-sh/uv#license) | 缺少时安装，用于管理识别环境 | MIT 或 Apache-2.0 |
| [CPython 3.12](https://docs.python.org/3/license.html) | 本机没有可用版本时由 uv 获取 | PSF License 2.0 及随附声明，预构建包另见 [python-build-standalone](https://github.com/astral-sh/python-build-standalone) |
| [Ultralytics](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) 和 [YOLO-World](https://docs.ultralytics.com/models/yolo-world/) | 检测和跟踪框架、开放词表检测权重 `yolov8l-worldv2.pt` | AGPL-3.0，另有[企业许可](https://www.ultralytics.com/license) |
| [Ultralytics CLIP 分支](https://github.com/ultralytics/CLIP/blob/main/LICENSE) | 从 Git 安装的文本与图像编码实现 | AGPL-3.0 |
| [OpenAI CLIP](https://github.com/openai/CLIP/blob/main/LICENSE) | [ViT-B/32 预训练模型](https://github.com/ultralytics/CLIP/blob/main/clip/clip.py) `ViT-B-32.pt` | 原项目 MIT，安装的分支见上行 |
| [SAM 2.1 Tiny](https://github.com/facebookresearch/sam2#license) | 分割与跟踪，Ultralytics 加载 `sam2.1_t.pt` | 原始模型权重 Apache-2.0，Ultralytics 实现按上方许可 |
| [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) | `depth-anything/Depth-Anything-V2-Small-hf` 权重及配置，估计前后层次 | Apache-2.0，仅指 Small 版本 |
| [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE) | 深度模型推理 | Apache-2.0 |
| [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE)、[TorchVision](https://github.com/pytorch/vision/blob/main/LICENSE) | 张量计算、视觉算子 | BSD 系列，附加组件许可见各发行包 |
| [Pillow](https://pypi.org/project/pillow/)、[NumPy](https://numpy.org/doc/stable/license.html) | 图像处理、数组计算 | MIT-CMU、BSD-3-Clause，二进制包另含第三方声明 |
| [OpenCV Python / headless](https://github.com/opencv/opencv-python#licensing) | 视频帧、光流和几何变换 | Python 打包脚本 MIT，OpenCV 4.5+ 为 Apache-2.0，随包库另有许可 |

安装识别组件不会把这些项目改成 MIT 许可。集成、部署或再分发时请单独核对相应版本及其依赖的条款，尤其是 Ultralytics 的 AGPL 和企业许可选项。

### 本机剪辑和备用识别环境

| 项目 | 用途 | 许可 |
|---|---|---|
| [FFmpeg / ffprobe](https://ffmpeg.org/legal.html) | 探测、转码和合成 | LGPL-2.1-or-later，启用 GPL 组件的构建按相应 GPL 版本，脚本需要 libx264 |
| [fontTools](https://pypi.org/project/fonttools/)、[librosa](https://pypi.org/project/librosa/) | 字形检查、音频能量 | MIT、ISC |
| [Apple Vision](https://developer.apple.com/documentation/vision) | macOS 系统识别框架 | 随 Apple 系统及开发工具提供，适用 Apple 条款 |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE) | Linux 检测，首次运行获取 [EfficientDet Lite0](https://ai.google.dev/edge/mediapipe/solutions/vision/object_detector) 和 [BlazeFace short-range](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector) | 框架 Apache-2.0，模型条款见各模型卡 |
| [rembg](https://github.com/danielgatis/rembg#license)、[ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) | 备用抠图和推理 | MIT |
| [U²-Net](https://github.com/xuebinqin/U-2-Net) | rembg 首次使用时获取 `u2netp` | 原项目 Apache-2.0 |

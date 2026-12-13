"""素材的绝对清晰度和亮度：每 0.5 秒量一次画面边缘有多糊（换算到成片像素，决定一段素材能不能用、最多能放大几倍）和画面亮度（太暗的镜头成片里接近黑屏）。

怎么量（代码算，跨素材可比）：原片全分辨率灰度帧上找出明显的边缘，比较原图和再模糊一次（σ=1 像素）后的边缘梯度，
梯度比 R 越接近 1 说明画面本来就糊。按 Zhuo & Sim 的散焦估计，边缘模糊半径 σ = 1 / sqrt(R² − 1)（原片像素），取边缘上的中位数。
对焦不准、数码变焦、手抖拖影都会让 σ 变大；大片纯色（天空、白墙）边缘太少时记 None，不当成糊。

成片里看到的模糊 = σ × 成片放大倍数：原片 3:4 裁切缩到成片宽 W 本身是一次缩放（1440 宽的素材 ×0.75），
运镜推近、跳切放大、缓推再乘上去。成片 σ 超过 BLUR_MAX 就糊得肉眼可见。
"""
import subprocess
import numpy as np
import cv2
from common import W, sdr_chain

STEP = 0.5            # 每 0.5 秒量一帧
BLUR_MAX = 1.0        # 成片像素里的边缘模糊半径上限：0.8 以下清楚，1.0 开始发软，1.1 以上肉眼可见地糊（2026-10-31 按 1:1 裁切图对过）


def frame_sigma(g):
    """一帧灰度图的边缘模糊半径（像素），边缘太少返回 None。"""
    g = g.astype(np.float32)

    def grad(x):
        return np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3))
    g0, g1 = grad(g), grad(cv2.GaussianBlur(g, (0, 0), 1.0))
    e = cv2.Canny(g.astype(np.uint8), 40, 100) > 0
    if e.sum() < 400: return None
    m = e & (g0 > np.percentile(g0[e], 50))
    R = g0[m] / (g1[m] + 1e-3)
    return round(float(np.median(np.clip(1 / np.sqrt(np.clip(R ** 2 - 1, 1e-3, None)), 0, 8))), 2)


def measure(clip):
    """整段素材每 STEP 秒一帧：[[秒, 边缘模糊半径 σ（原片像素，或 None）, 亮度中位数 0-255], ...]。"""
    w, h = clip['width'], clip['height']
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', clip['path'], '-vf', f"{sdr_chain(clip['hdr'])},fps={1 / STEP}",
                        '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True)
    buf = np.frombuffer(r.stdout, np.uint8)
    n = len(buf) // (w * h)
    out = []
    for i in range(n):
        g = buf[i * w * h:(i + 1) * w * h].reshape(h, w)
        out.append([round(i * STEP, 2), frame_sigma(g), int(np.median(g[::4, ::4]))])
    return out


def base_scale(clip):
    """不放大时，原片 3:4 裁切缩到成片宽的倍数（1440 宽素材 0.75，1080 宽素材 1.0）。"""
    return W / min(clip['width'], clip['height'] * 3 / 4)


def native_blur(clip, t0, t1):
    """t0-t1 这段的模糊半径（原片像素）：取 75 分位，偶尔一帧清楚不算数；没量过或全是纯色画面返回 None。"""
    vs = [r[1] for r in clip.get('blur') or [] if t0 - STEP / 2 <= r[0] <= t1 + STEP / 2 and r[1] is not None]
    return float(np.percentile(vs, 75)) if vs else None


def luma(clip, t0, t1):
    """t0-t1 这段画面亮度中位数（0-255，素材原样、不调曝光）；没量过返回 None。"""
    vs = [r[2] for r in clip.get('blur') or [] if t0 - STEP / 2 <= r[0] <= t1 + STEP / 2 and len(r) > 2]
    return float(np.median(vs)) if vs else None


def out_blur(clip, t0, t1, zoom=1.0):
    """放大 zoom 倍后，成片里这段的模糊半径（成片像素）。"""
    s = native_blur(clip, t0, t1)
    return None if s is None else s * base_scale(clip) * zoom


def max_zoom(clip, t0, t1):
    """这段素材在成片里最多还能放大几倍而不糊（至少 1.0：不放大时能不能用由 out_blur 判）。"""
    b = out_blur(clip, t0, t1)
    return 4.0 if b is None else round(max(1.0, BLUR_MAX / max(b, 1e-3)), 3)

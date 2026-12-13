"""开场库（和第二批 ODD 片里的「大包装」）的公共部分：缓动、关键帧插值、贴图、轨道基类：每个开场是一条跨镜头的动画轨道，从 t0 开始、到 t1 结束，可以挂在任何模板上。

轨道来源：模板 hook（type 是这里的编号）+ 模板 slot.effects 里 A 开头的条目 + 计划里的 "tracks"。计划里 "hook": {"type": "A5", ...} 可换开场。
每个轨道类：
  NEEDS = {相对镜头位: {蒙版名: 规格}}     渲染前统一抠轮廓（0 = 轨道开始所在的镜头位，1 = 下一个……）
  DETECT = {相对镜头位: [英文物体名]}       渲染前在这个镜头位第一帧里找这些物体（球、路牌、手机、手……）
  slot_ready(ctx, rel)                      镜头位解码好之后调用，可以改底片（受击红闪）、记下位置
  draw(ctx, rel, k, t, top, behind)         每帧画到图层上（behind = 夹在前景后面）
时间和位置参数取自 ODD 原片逐帧测量（逐帧记录/ 各条「开场逐帧拆解」），按 30fps、3:4 画面归一化。
"""

import math, re
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from common import FPS, find_font
import props
import effects as fx
import layers


def ease_out(x, p=3): x = min(max(x, 0.0), 1.0); return 1 - (1 - x) ** p
def ease_in_out(x): x = min(max(x, 0.0), 1.0); return 3 * x * x - 2 * x * x * x


def interp_track(keys, f):
    """keys: [(帧, 值或值的元组)]，按帧线性插值（关键帧本身来自原片逐帧测量，已经带着缓动）。"""
    if f <= keys[0][0]: return keys[0][1]
    for (f0, v0), (f1, v1) in zip(keys, keys[1:]):
        if f0 <= f <= f1:
            u = (f - f0) / max(1e-6, f1 - f0)
            if isinstance(v0, (tuple, list)): return tuple(a + (b - a) * u for a, b in zip(v0, v1))
            return v0 + (v1 - v0) * u
    return keys[-1][1]


def paste(layer, img, center, angle=0.0, alpha=1.0, sx=1.0, sy=1.0, anchor=(0.5, 0.5)):
    """把贴图按缩放、旋转（顺时针为正）、透明度贴到图层上，center 是锚点在图层上的像素位置。"""
    if img is None or alpha <= 0.01: return
    if sx != 1 or sy != 1:
        img = img.resize((max(1, int(img.width * sx)), max(1, int(img.height * sy))), Image.LANCZOS)
    if angle:
        ax, ay = img.width * anchor[0], img.height * anchor[1]
        big = Image.new('RGBA', (img.width * 2 + 4, img.height * 2 + 4), (0, 0, 0, 0))
        big.alpha_composite(img, (int(big.width / 2 - ax), int(big.height / 2 - ay)))
        img = big.rotate(-angle, resample=Image.BICUBIC); anchor = (0.5, 0.5)
    if alpha < 1:
        a = img.split()[3].point(lambda v: int(v * alpha)); img = img.copy(); img.putalpha(a)
    x, y = int(round(center[0] - img.width * anchor[0])), int(round(center[1] - img.height * anchor[1]))
    box = (max(0, x), max(0, y), min(layer.width, x + img.width), min(layer.height, y + img.height))
    if box[2] <= box[0] or box[3] <= box[1]: return
    layer.alpha_composite(img.crop((box[0] - x, box[1] - y, box[2] - x, box[3] - y)), (box[0], box[1]))


def _mat_pt(ctx, k, xy):
    """原始画面坐标 → 加了运镜后的第 k 帧坐标（贴在场景里的东西要跟着推镜一起放大漂移）。"""
    if ctx.mats is None: return xy
    A = ctx.mats[min(k, len(ctx.mats) - 1)]
    return (A[0, 0] * xy[0] + A[0, 1] * xy[1] + A[0, 2], A[1, 0] * xy[0] + A[1, 1] * xy[1] + A[1, 2])


def _mat_scale(ctx, k):
    if ctx.mats is None: return 1.0
    A = ctx.mats[min(k, len(ctx.mats) - 1)]
    return float(math.hypot(A[0, 0], A[1, 0]))


def _box_center(b, w, h): return ((b[0] + b[2]) / 2 * w, (b[1] + b[3]) / 2 * h)


def song_parts(tpl, plan):
    """歌名、歌手：计划里 hook.song / hook.artist 优先，否则从模板 song 字段（如「《苏州河》（薛凯琪）」）拆出来。"""
    hk = plan.get('hook') or {}
    s = tpl.get('song') or ''
    m = re.search(r'《([^》]+)》', s)
    title = hk.get('song') or (m.group(1) if m else (s.strip('（）()') if s and '原声' not in s else ''))
    a = re.search(r'（([^）]*)）\s*$', s)
    artist = hk.get('artist') or (a.group(1).replace('原唱', '').strip() if a and '原声' not in a.group(1) else '')
    return title or (plan.get('name') or 'ODD'), artist or (plan.get('name') or 'ODD')


class Track:
    NEEDS, DETECT = {}, {}

    def __init__(self, spec, env):
        self.spec, self.env = spec, env
        self.t0, self.t1 = spec['t0'], spec['t1']
        self.w, self.h = env['w'], env['h']
        self.S = self.w / 1080
        self.found = {}                       # 相对镜头位 → 检测到的物体（归一化框，原始画面坐标）

    ORIGIN = 0          # 原片里轨道开始那一刻对应的关键帧帧号（关键帧表按原片帧号记）

    def f_of(self, t): return (t - self.t0) * FPS + self.ORIGIN

    def slot_ready(self, ctx, rel): pass

    def draw(self, ctx, rel, k, t, top, behind): pass

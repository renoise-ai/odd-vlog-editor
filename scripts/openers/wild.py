"""旷野（a6_wild）的开场轨道：A6 动态 emoji 踢飞。"""
import math
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from common import FPS, find_font
import props
import layers
from .base import Track, interp_track, paste, _box_center, _mat_pt


# ======================================================================
# A6 旷野：动态 emoji 盖住球 → 踢飞 → 下一镜飞到路牌上盖住 → 再下一镜锁在地面、被手挡住
# 原片是同一个 🥰 角色连续变形的帧动画（闭眼笑 → 睁眼挑眉 → 头顶红点长成星芒再变细圆环 → 歪头斜眼 → 路牌上果冻蠕动），
# 这里整套用代码画：底脸取 Apple 😶 的渐变黄脸（抹掉眼睛），五官、腮红、星芒、圆环、空心心用 PIL 画，实心心用 Apple ❤️ 做精灵。
# 帧号 60f = 原片 60fps 帧号（第 1、2 镜连续计数，第 3 镜从 0 重播）；位置单位 R = 脸半径，原点是脸心，y 向下。
# 实测来源：逐帧记录/a6_wild.md §1.3、audit_emoji-kick.md，局部放大 audit/emoji-kick/zoom/z_anim_shot1/2、z_shot1_fly、z_shot3。
# ======================================================================

RED = (226, 36, 46)
RED_D = (196, 30, 40)          # 头顶装饰线条比实心心暗一档（原片 60f20-26）
BROWN = (112, 60, 10)
_SRC = {}


def _apple_src(ch):
    """Apple 彩色 emoji 160 号位图原样取出（不裁不缩），返回 RGBA 数组；没有这个字体返回 None。"""
    if ch not in _SRC:
        try:
            f = ImageFont.truetype(find_font(*props.EMOJI_FONT), 160)
            im = Image.new('RGBA', (220, 220), (0, 0, 0, 0))
            ImageDraw.Draw(im).text((110, 110), ch, font=f, embedded_color=True, anchor='mm')
            a = np.array(im)
            _SRC[ch] = a if a[..., 3].max() > 0 else None
        except Exception:
            _SRC[ch] = None
    return _SRC[ch]


def _face_base():
    """底脸：😶 的黄脸去掉两只眼（按深棕取掩膜膨胀后 inpaint），返回 (RGB float 数组, 圆心 x, y, 半径)；没有 Apple 字体时退回代码画的渐变。"""
    if 'base' in _SRC: return _SRC['base']
    a = _apple_src('😶')
    if a is not None:
        al = a[..., 3]; ys, xs = np.where(al > 128)
        r = (xs.max() - xs.min()) / 2; cx = (xs.min() + xs.max()) / 2; cy = ys.min() + r
        rgb = np.ascontiguousarray(a[..., :3])
        yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]
        inner = (xx - cx) ** 2 + (yy - cy) ** 2 < (0.8 * r) ** 2
        dark = ((rgb[..., 0] < 215) & (rgb[..., 1] < 165) & inner).astype(np.uint8)       # 只抹脸中间的眼睛，不碰边缘的橙色描边
        dark = cv2.dilate(dark, np.ones((5, 5), np.uint8))
        rgb = cv2.inpaint(rgb, dark * 255, 6, cv2.INPAINT_TELEA)
        out = ((al < 230) | ((xx - cx) ** 2 + (yy - cy) ** 2 > (0.97 * r) ** 2)).astype(np.uint8)   # 轮廓外补成边缘色，放大变形不混黑
        rgb = cv2.inpaint(rgb, out * 255, 4, cv2.INPAINT_TELEA)
        _SRC['base'] = (rgb.astype(np.float32), cx, cy, r)
    else:
        n = 160; yy, xx = np.mgrid[:n, :n] / (n / 2) - 1
        t = np.clip((yy + 1) / 2, 0, 1)[..., None]
        top, mid, bot = np.array([255, 250, 190.]), np.array([255, 222, 60.]), np.array([240, 150, 20.])
        rgb = np.where(t < 0.5, top + (mid - top) * t * 2, mid + (bot - mid) * (t - 0.5) * 2)
        rim = np.clip((np.hypot(xx, yy) - 0.88) / 0.12, 0, 1)[..., None]
        _SRC['base'] = ((rgb * (1 - rim) + np.array([235, 145, 15.]) * rim).astype(np.float32), n / 2, n / 2, n / 2)
    return _SRC['base']


def _heart_pts(cx, cy, w, ang=0.0, n=72):
    """心形曲线（16sin³t 那条），宽 w，中心 (cx, cy)，顺时针转 ang 度。"""
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        pts.append((16 * math.sin(t) ** 3 / 32 * w, -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)) / 32 * w + 0.06 * w))
    return _rot(pts, cx, cy, ang)


def _heart_src():
    if 'heart' not in _SRC:
        a = _apple_src('❤️')
        if a is not None:
            im = Image.fromarray(a)
        else:
            im = Image.new('RGBA', (320, 300), (0, 0, 0, 0))
            ImageDraw.Draw(im).polygon(_heart_pts(160, 150, 300), fill=RED + (255,))
        _SRC['heart'] = im.crop(im.getbbox())
    return _SRC['heart']


def _rot(pts, cx, cy, ang):
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in pts]


def _crescent(d, cx, cy, w, curv, thick, ang, fill):
    """弯眉 / 闭眼 / 闭口笑：中间粗两头细的弧，curv > 0 往上拱，< 0 往下兜，两头圆头。"""
    up, dn = [], []
    for i in range(25):
        u = -1 + 2 * i / 24
        y = -curv * (1 - u * u)
        t = thick * (0.42 + 0.58 * math.sqrt(max(0.0, 1 - u * u))) / 2
        up.append((u * w / 2, y - t)); dn.append((u * w / 2, y + t))
    d.polygon(_rot(up + dn[::-1], cx, cy, ang), fill=fill)
    for x, y in _rot([(-w / 2, 0), (w / 2, 0)], cx, cy, ang):
        r = thick * 0.21
        d.ellipse((x - r, y - r, x + r, y + r), fill=fill)


def _ellipse(d, cx, cy, rx, ry, ang, fill):
    d.polygon(_rot([(rx * math.cos(2 * math.pi * i / 48), ry * math.sin(2 * math.pi * i / 48)) for i in range(48)], cx, cy, ang), fill=fill)


def _mouth(d, cx, cy, w, depth, ang, fill):
    """张嘴笑：上沿是两头微翘的笑线，下沿是深半月。"""
    us = np.linspace(-1, 1, 21)
    top = [(u * w / 2, 0.10 * depth * (1 - u * u) - 0.12 * depth * u * u) for u in us]
    bot = [(u * w / 2, depth * math.sqrt(max(0.0, 1 - u * u)) ** 0.9 - 0.12 * depth * u * u) for u in us[::-1]]
    d.polygon(_rot(top + bot, cx, cy, ang), fill=fill)


# ---------------- 🥰 角色关键帧表（60f，单位 R） ----------------
# 五官：闭眼（60f0-7）→ 半睁（60f8）→ 睁眼挑眉（60f10）；60f38-46 自转中换成歪头脸（左眼大而斜、右眼小、嘴斜），路牌上一直是歪头脸；
# 60f75-77 嘴收成闭口笑；60f81 右眼眯起（z_anim_shot1/2）
EYE_OPEN = [(0, 0.0), (7, 0.0), (8, 0.45), (10, 1.0)]
BLUSH = [(0, 1.0), (8, 0.55), (10, 0.0)]
TILT = [(0, 0.0), (38, 0.0), (46, 1.0)]
MOUTH_OPEN = [(0, 1.0), (75, 1.0), (77, 0.0)]
SQUINT = [(0, 0.0), (79, 0.0), (81, 1.0)]
# 五官布局：正脸量自 Apple ☺️ 位图（眉 y−0.39、闭眼 y−0.06、嘴 y+0.48），睁眼按审计（脸宽 9%×14%）；歪头脸量自原片 60f53-57 路牌帧
LAYOUT = {
    #          眉L (x, y, 宽, 角)        眉R                      眼L (x, y, rx, ry, 角)           眼R                             嘴 (x, y, 宽, 深, 角)
    'front': ((-0.40, -0.42, 0.44, -6), (0.42, -0.42, 0.44, 6), (-0.29, -0.10, 0.095, 0.15, 0), (0.31, -0.10, 0.095, 0.15, 0), (0.02, 0.38, 0.60, 0.21, 0)),
    'tilt': ((-0.40, -0.58, 0.36, -28), (0.50, -0.60, 0.42, 22), (-0.26, -0.20, 0.14, 0.26, -22), (0.42, -0.26, 0.11, 0.18, -12), (0.02, 0.28, 0.72, 0.34, -18)),
}
# 实心心 (x, y, 宽, sx, sy, 角, 透明度)：
#   A 右上大心（脸宽 35%）→ 60f16 缩成红点 → 自转中在左上长回来 → 路牌左上扁心 → 60f61 换成放射短线
#   B 左下 → 60f10 贴左颊压成竖水滴（高宽比约 1.4、一半露在脸外）→ 60f44-46 被甩出脸外 → 60f48 左下小心 → 路牌左下 / 左颊
#   C 右下 → 右颊水滴 → 右侧大心 → 路牌右上大心 → 60f61 拉成水滴 → 60f77 炸成星芒
HEARTS = {
    'A': [(0, (0.80, -0.72, 0.70, 1, 1, 14, 1)), (14, (0.82, -0.74, 0.66, 1, 1, 14, 1)), (16, (0.86, -0.82, 0.12, 1, 1, 14, 0)),
          (26, (-0.74, -0.47, 0.20, 1, 1, -15, 0)), (30, (-0.74, -0.47, 0.64, 1, 1, -15, 1)), (48, (-0.74, -0.50, 0.66, 1, 1, -15, 1)),
          (53, (-0.72, -0.84, 0.50, 1.3, 0.55, -22, 1)), (59, (-0.74, -0.86, 0.50, 1.25, 0.55, -22, 1)), (61, (-0.80, -0.88, 0.30, 1.2, 0.5, -22, 0))],
    'B': [(0, (-0.80, 0.56, 0.66, 1, 1, -10, 1)), (8, (-0.80, 0.52, 0.66, 1, 1, -8, 1)), (10, (-0.90, 0.42, 0.62, 0.58, 1.12, -4, 1)),
          (26, (-0.90, 0.42, 0.62, 0.58, 1.12, -4, 1)), (32, (-0.95, 1.00, 0.52, 1, 1, -15, 1)), (42, (-0.95, 1.05, 0.52, 1, 1, -15, 1)), (46, (-1.05, 1.40, 0.52, 1, 1, -15, 1)),
          (48, (-0.95, 1.00, 0.50, 1, 1, -15, 1)), (53, (-0.95, 0.55, 0.36, 0.9, 1.1, -10, 1)), (63, (-0.95, 0.45, 0.40, 0.8, 1.1, -10, 1)),
          (69, (-0.98, 0.32, 0.50, 0.9, 1.0, -10, 1)), (82, (-0.96, 0.24, 0.56, 0.9, 1.0, -10, 1))],
    'C': [(0, (0.74, 0.74, 0.62, 1, 1, 10, 1)), (8, (0.74, 0.72, 0.62, 1, 1, 8, 1)), (10, (0.86, 0.60, 0.62, 0.58, 1.12, 4, 1)),
          (26, (0.86, 0.60, 0.62, 0.58, 1.12, 4, 1)), (32, (0.90, -0.08, 0.64, 1, 1, 20, 1)), (42, (0.95, 0.0, 0.64, 1, 1, 20, 1)), (46, (1.15, -0.05, 0.64, 1, 1, 20, 1)),
          (48, (0.88, -0.10, 0.66, 1, 1, 20, 1)), (53, (0.92, -0.40, 0.62, 1, 1.1, 35, 1)), (61, (0.92, -0.56, 0.62, 0.72, 1.4, 32, 1)),
          (73, (0.92, -0.60, 0.60, 0.70, 1.45, 32, 1)), (75, (0.95, -0.74, 0.45, 0.7, 1.2, 32, 0.8)), (76.5, (0.98, -0.86, 0.25, 0.7, 1.0, 32, 0))],
}


def _deco(d, f, R, ox, oy, k):
    """头顶的红色小装饰（全部代码画）：60f16 红点 → 60f18-20 描边星芒 → 60f22-24 细圆环带 2-3 个小点 → 60f26 圆环变大变淡（第 1、3 镜）；
    路牌上 60f61-67 左上放射短线、60f69-73 左上空心心（线宽约 4px/225）、60f75 淡成细线、60f77-79 右上星芒、60f81 右上小圆环加两段短线。"""
    lw = max(1.5 * k, 0.045 * R)

    def P(x, y): return (ox + x * R, oy + y * R)

    def rays(cx, cy, angs, r0, r1, wid):
        for th in angs:
            d.line([(cx + r0 * math.cos(th), cy + r0 * math.sin(th)), (cx + r1 * math.cos(th), cy + r1 * math.sin(th))], fill=RED_D + (255,), width=max(1, int(wid)))

    def star(x, y, r, n=8, seed=0):
        rng = np.random.default_rng(seed)
        cx, cy = P(x, y)
        for i in range(n):
            th = 2 * math.pi * i / n + rng.uniform(-0.2, 0.2)
            rays(cx, cy, [th], r * R * rng.uniform(0.25, 0.4), r * R * rng.uniform(0.75, 1.1), lw * 1.2)
        rr = r * R * 0.22
        d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=RED_D + (255,), width=max(1, int(lw)))

    def ring(x, y, r, a=1.0, wid=1.0, dots=True):
        cx, cy = P(x, y); rr = r * R
        d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=RED_D + (int(255 * a),), width=max(1, int(lw * wid)))
        if dots:
            rays(cx, cy, [0.3 + i * 1.05 for i in range(6)], rr * 1.05, rr * 1.45, lw * 1.1)
            for th, dist, sz in ((-0.6, 1.45, 0.16), (2.3, 1.5, 0.12), (1.0, 1.55, 0.1)):
                px, py = cx + rr * dist * math.cos(th), cy + rr * dist * math.sin(th); s = max(1.0 * k, rr * sz)
                d.ellipse((px - s, py - s, px + s, py + s), fill=RED_D + (int(255 * a),))

    if 15 <= f < 17:
        cx, cy = P(0.86, -0.84); rr = 0.11 * R; d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=RED_D + (255,))
    elif 17 <= f < 19:
        star(0.88, -0.86, 0.17, seed=1)
    elif 19 <= f < 21:
        star(0.90, -0.88, 0.26, seed=2)
    elif 21 <= f < 25:
        ring(0.92, -0.90, 0.15 + 0.01 * (f - 21))
    elif 25 <= f < 29:
        ring(0.95, -0.95, 0.24 + 0.03 * (f - 25), a=0.65 - 0.12 * (f - 25), wid=0.8, dots=False)
    if 61 <= f < 68:
        cx, cy = P(-0.78, -0.84)
        rays(cx, cy, (-2.6, -2.0, -1.4), 0.12 * R, 0.38 * R, lw * 1.4)
    if 68 <= f < 79:
        a = 1.0 if f < 74 else max(0.0, 1 - (f - 74) / 5)
        pts = _heart_pts(*P(-0.78, -0.88), 0.50 * R, -18)
        d.line(pts + pts[:1], fill=RED_D + (int(255 * a),), width=max(1, int(lw * (1.7 if f < 74 else 0.7))), joint='curve')
    if 77 <= f < 80:
        star(1.00, -0.86, 0.30, seed=5)
    if f >= 80:
        ring(1.02, -0.95, 0.13, dots=False)
        rays(*P(1.02, -0.95), (-2.6, 0.5), 0.22 * R, 0.36 * R, lw)


def hearts_face(f, D, k=2, rim=0.0):
    """第 f 帧（60f，见上方关键帧表）的 🥰 角色，脸直径 D 像素。画布边长 2.3D、脸心在正中（四周留出甩出去的心和头顶装饰）。
    rim：额外的橙色外圈带宽（单位 R），路牌上那段放大后原片有约 6-8px/225 的橙圈。"""
    C = int(math.ceil(2.3 * D)); Ck = C * k; R = D / 2 * k; ox = oy = Ck / 2
    # 底脸：Apple 渐变黄脸放大，轮廓用代码画的正圆（超采样，放大到 400px 也是利边）
    rgb, bx, by, br = _face_base()
    s = R / br
    face = cv2.warpAffine(rgb, np.float32([[s, 0, ox - bx * s], [0, s, oy - by * s]]), (Ck, Ck), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    yy, xx = np.mgrid[:Ck, :Ck].astype(np.float32)
    dist = R - np.hypot(xx - ox, yy - oy)
    alpha = np.clip(dist / k + 0.5, 0, 1)
    if rim > 0:
        g = (np.clip(1 - dist / (rim * R), 0, 1) ** 1.4)[..., None] * 0.8
        face = face * (1 - g) + np.float32([236, 146, 18]) * g
    bl = interp_track(BLUSH, f)          # 腮红（闭眼态）
    if bl > 0.01:
        for sx_ in (-1, 1):
            g = np.exp(-(((xx - (ox + sx_ * 0.58 * R)) / (0.24 * R)) ** 2 + ((yy - (oy + 0.12 * R)) / (0.17 * R)) ** 2))[..., None] * 0.55 * bl
            face = face * (1 - g) + np.float32([255, 112, 62]) * g
    img = Image.fromarray(np.dstack([face.clip(0, 255), alpha * 255]).astype(np.uint8), 'RGBA')
    d = ImageDraw.Draw(img)

    def P(x, y): return (ox + x * R, oy + y * R)
    u = interp_track(TILT, f)
    L = [tuple(a + (b - a) * u for a, b in zip(fa, ta)) for fa, ta in zip(LAYOUT['front'], LAYOUT['tilt'])]
    eo = interp_track(EYE_OPEN, f)
    col = BROWN + (255,)
    for x, y, w, ang in L[:2]:                                   # 眉毛，睁眼时上挑
        _crescent(d, *P(x, y - 0.07 * eo), w * R, 0.07 * R, 0.072 * R, ang, col)
    sq = interp_track(SQUINT, f)
    for j, (x, y, rx, ry, ang) in enumerate(L[2:4]):            # 眼睛：闭眼 = 往上拱的弧（☺️ 量得宽 0.36R），睁眼 = 竖椭圆；右眼 60f81 眯成弧
        e = eo * (1 - 0.8 * sq if j == 1 else 1)
        if e < 0.3:
            _crescent(d, *P(x + (0.01 if j else -0.01), y + 0.05), (0.36 if eo < 0.3 else 2.4 * rx) * R, 0.06 * R, 0.10 * R, ang, col)
        else:
            _ellipse(d, *P(x, y + ry * (1 - e) * 0.5), rx * R * (1 + 0.5 * (1 - e)), ry * R * e, ang, col)
    mx, my, mw, mdep, mang = L[4]                                # 嘴：张嘴半月 → 60f75-77 收成闭口笑
    mo = interp_track(MOUTH_OPEN, f)
    if mo > 0.25:
        _mouth(d, *P(mx, my - 0.02), mw * R, mdep * R * mo, mang, col)
    else:
        _crescent(d, *P(mx, my + 0.10), mw * 0.78 * R, -0.17 * R, 0.19 * R, mang * 0.4, col)
    hs = _heart_src()                                            # 实心心：Apple ❤️ 精灵按关键帧挪位、缩放、压成水滴
    for key in ('B', 'C', 'A'):
        x, y, w, sx, sy, ang, a = interp_track(HEARTS[key], f)
        if a < 0.02 or w < 0.03: continue
        h = hs.resize((max(2, int(w * R * sx)), max(2, int(w * R * hs.height / hs.width * sy))), Image.LANCZOS)
        h = h.rotate(-ang, resample=Image.BICUBIC, expand=True)
        if a < 1: h.putalpha(h.split()[3].point(lambda v: int(v * a)))
        cx, cy = P(x, y)
        img.alpha_composite(h, (int(cx - h.width / 2), int(cy - h.height / 2)))
    _deco(d, f, R, ox, oy, k)
    return img.resize((C, C), Image.LANCZOS)


# ---------------- 运动效果（都在预乘 alpha 上做，边缘不发黑） ----------------

def _premul(img):
    a = np.array(img).astype(np.float32) / 255
    a[..., :3] *= a[..., 3:4]
    return a


def _unpremul(a):
    out = a.copy()
    out[..., :3] /= np.maximum(out[..., 3:4], 1e-4)
    return Image.fromarray((out.clip(0, 1) * 255 + 0.5).astype(np.uint8), 'RGBA')


def _spin_blur(img, ang, arc, n=28):
    """旋转模糊：转到 ang（顺时针为正），在 ±arc/2 的弧上取 n 个角度求平均（不是叠加）：脸轮廓仍是圆、边缘软一圈，五官和心抹成弧形条纹。
    画布本身留了 2.3 倍脸径的透明边，旋转不会切角。"""
    a = _premul(img); hgt, wid = a.shape[:2]; c = (wid / 2, hgt / 2)
    angs = [ang] if arc < 1 else np.linspace(ang - arc / 2, ang + arc / 2, n)
    acc = np.zeros_like(a)
    for t in angs:
        acc += cv2.warpAffine(a, cv2.getRotationMatrix2D(c, -float(t), 1.0), (wid, hgt), flags=cv2.INTER_LINEAR)
    return _unpremul(acc / len(angs))


def _line_blur(img, dx, dy, one_sided=False):
    """沿 (dx, dy) 的运动模糊，长度 = |(dx, dy)|。one_sided：拖尾只拖在运动方向后面、越远越淡（第 2 镜飞入）。画布四周先补边，拖影不被切。"""
    L = int(math.hypot(dx, dy))
    if L < 2: return img
    a = cv2.copyMakeBorder(_premul(img), L, L, L, L, cv2.BORDER_CONSTANT, value=0)
    ux, uy = dx / L, dy / L
    K = np.zeros((2 * L + 1, 2 * L + 1), np.float32)
    for i in range(L + 1):
        j = i if one_sided else i - L / 2
        K[int(round(L + uy * j)), int(round(L + ux * j))] += (1 - i / (L + 1)) ** 0.7 if one_sided else 1      # 单侧：取前方像素 = 拖尾在后
    return _unpremul(cv2.filter2D(a, -1, K / K.sum(), borderType=cv2.BORDER_CONSTANT))


def _stretch(img, ang, along, across):
    """沿 ang 方向（度，画面坐标，y 向下）拉伸 along 倍、垂直方向缩 across 倍，绕画布中心，预乘 alpha 上做。"""
    a = _premul(img); hgt, wid = a.shape[:2]
    t = math.radians(ang); R = np.float64([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    M = R @ np.diag([along, across]) @ R.T
    c = np.float64([wid / 2, hgt / 2])
    A = np.hstack([M, (c - M @ c)[:, None]])
    return _unpremul(cv2.warpAffine(a, A, (wid, hgt), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0))


def _jelly(img, t, sy=1.22):
    """路牌上的果冻脸：以脸心为原点做径向形变 r' = r·(1 + Σ aₙ·sin(nθ + φₙ(t)))，相位随时间慢漂（相邻 30fps 帧轮廓只变 2-3%，连续蠕动不是乱抖），
    再整体拉高 sy（原片 225×275、高宽比 1.22，左上鼓、右下收）。五官跟着脸一起扭；双线性插值，留一点放大的阶梯感。"""
    a = _premul(img); hgt, wid = a.shape[:2]; cx, cy = wid / 2, hgt / 2
    yy, xx = np.mgrid[:hgt, :wid].astype(np.float32)
    X, Y = xx - cx, (yy - cy) / sy
    th = np.arctan2(Y, X); r = np.hypot(X, Y)
    f = (1 + 0.035 * np.sin(th + 3.93) - 0.03 * np.sin(th) - 0.045 * np.cos(4 * th) + 0.025 * np.sin(2 * th + 0.6)
         + 0.025 * np.sin(3 * th + 1.2 * t + 0.4) + 0.012 * np.sin(5 * th + 1.5 * t))      # 左上鼓、顶宽、圆角方，后两项随时间蠕动
    rs = r / f
    mx = (cx + rs * np.cos(th)).astype(np.float32); my = (cy + rs * np.sin(th)).astype(np.float32)
    return _unpremul(cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0))


def _ok_box(b, min_w=0.0):
    """检测框要完整在画面里、中心在画面中部；贴边或出画的（半个杯子、角落里的小红点）不要。"""
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return b[0] > 0.02 and b[1] > 0.02 and b[2] < 0.98 and b[3] < 0.98 and 0.12 <= cx <= 0.88 and 0.12 <= cy <= 0.85 and b[2] - b[0] >= min_w


def _clamp_path(path, half, w, h):
    """跟踪路径夹在画面内（留 0.03W 边），跟丢跑出去就冻在最后一个合法位置。"""
    out, last, m = [], None, 0.03 * w
    for p in path:
        x, y = float(p[0]), float(p[1])
        inside = half + m <= x <= w - half - m and half + m <= y <= h - half - m
        if not inside and last is not None:
            out.append(last); continue
        last = (min(max(x, half + m), w - half - m), min(max(y, half + m), h - half - m)); out.append(last)
    return out


def _floor_point(frame, want=(0.83, 0.21)):
    """第 3 镜锁地面：取画面底边的颜色当「地面色」，从底边连通出地面区域，选离原片落点 (0.83, 0.21) 最近、周围大半是地面的点。
    原片是俯拍木地板（整幅都是地面），结果就是原片落点；平视的素材会落到下方的地面上。"""
    h, w = frame.shape[:2]
    sw, sh = 96, int(96 * h / w)
    lab = cv2.cvtColor(cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB).astype(np.float32)
    ref = np.median(lab[int(sh * 0.85):].reshape(-1, 3), axis=0)
    mask = (np.linalg.norm((lab - ref) * np.float32([0.5, 1, 1]), axis=2) < 22).astype(np.uint8)
    _, cc = cv2.connectedComponents(mask)
    keep = [v for v in np.unique(cc[sh - 1]) if v > 0]
    cov = cv2.blur(np.isin(cc, keep).astype(np.float32), (15, 15)) if keep else np.ones((sh, sw), np.float32)
    best, bd = None, 1e9
    for y in np.linspace(0.12, 0.85, 30):
        for x in np.linspace(0.15, 0.88, 30):
            if cov[int(y * (sh - 1)), int(x * (sw - 1))] < 0.7: continue
            dd = (x - want[0]) ** 2 + (y - want[1]) ** 2
            if dd < bd: best, bd = (x, y), dd
    return best or want


# ---------------- 第 1 镜起飞动机：emoji 是被什么弄飞的 ----------------
# 原片是小孩一脚踢中盖着 emoji 的球（60f28 = 30fps 第 14 帧），球带着 emoji 旋转飞出、紧接甩镜。用户素材里多半没有「踢」，按素材里真实发生的动作找起飞理由，三档：
#   1 跟物体：首帧检测到的小物体（球、瓶子、玩具……）逐帧抠轮廓跟住，emoji 全程贴在它身上；物体相对背景的速度峰值（突然被抛 / 被踢 / 被撞）、
#     或它和人 / 动物轮廓接触后分开的那一帧就是起飞帧，飞出方向 = 物体真实运动方向。物体被拉出画面蓄力时（手往后一收再扔），emoji 扒在画面边上被拽长、挣扎。
#   2 被主体碰飞：没有在动的小物体，emoji 放在人 / 动物脚边的地面上，在靠近 emoji 的身体部位动作最大（光流峰值）那一帧被碰飞，方向顺着这一下的动作。
#   3 自己蹦走：画面里没有主体，emoji 先压扁蓄力 3 帧，在原片起飞拍点拉长起跳，像角色主动跳走。
# 起飞之后三档共用一条飞行线：在「世界坐标」（去掉运镜）里从起飞点沿起飞方向出发，缓出减速，落到本镜末帧画面 (0.24, 0.43)（接第 2 镜从左边飞入）；
# 画面坐标 = 运镜矩阵 × 世界坐标，所以甩镜段 emoji 是被镜头甩回画面的（镜头追着它甩），不是自己掉头。
KICK_K = 14                      # 原片起飞拍点（30fps 帧，60f28）
FLY_END = (0.24, 0.43)           # 第 1 镜末帧 emoji 在画面上的位置（原片 60f48），第 2 镜从这里飞入
PROPS = ['ball', 'balloon', 'bottle', 'can', 'toy', 'plush toy', 'fruit', 'cup', 'mug']
LIVING = ['person', 'dog', 'cat', 'bird', 'duck', 'horse', 'cow', 'sheep']
TW, TH = layers.MW, layers.MH    # 跟踪分析用的分辨率


def _sam_track(frames, boxes):
    """在本镜画面（已加运镜，和贴图同一坐标）里逐帧抠出每个框里的物体，一个物体一个任务（多物体同跑时，物体出画后编号会错位）。
    返回每个框一组 [帧, TH, TW] 0/255 蒙版；没装识别环境返回 None。按画面内容和框缓存。"""
    import hashlib, json, os, subprocess
    import perceive
    if not boxes or not perceive.available(): return [None] * len(boxes)
    small = [cv2.resize(f, (TW, TH), interpolation=cv2.INTER_AREA) for f in frames]
    key = hashlib.md5(np.stack(small[::3])[:, ::8, ::8].tobytes() + json.dumps(boxes).encode()).hexdigest()[:12]
    cdir = os.path.expanduser('~/.cache/odd-vlog/a6_track'); os.makedirs(cdir, exist_ok=True)
    vid, outs = os.path.join(cdir, key + '.mp4'), [os.path.join(cdir, f'{key}_{i}.npz') for i in range(len(boxes))]
    todo = [dict(op='track', video=vid, boxes=[b], out=o) for b, o in zip(boxes, outs) if not os.path.exists(o)]
    if todo:
        if not os.path.exists(vid):
            enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{TW}x{TH}', '-r', str(FPS),
                                    '-i', '-', '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', vid], stdin=subprocess.PIPE)
            for f in small: enc.stdin.write(np.ascontiguousarray(f).tobytes())
            enc.stdin.close(); enc.wait()
        print(f'开场 A6 起飞动机：逐帧抠 {len(todo)} 个物体', flush=True)
        perceive.run_jobs(todo, cdir)
    res = []
    for o in outs:
        m = np.load(o)['masks'][0]
        if len(m) < len(frames): m = np.concatenate([m, np.zeros((len(frames) - len(m),) + m.shape[1:], m.dtype)])
        res.append(m[:len(frames)])
    return res


def _grays(frames):
    return [cv2.cvtColor(cv2.resize(f, (TW, TH), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY) for f in frames]


def _bg_flow(grays, excl):
    """背景（去掉物体和主体轮廓）每帧到下一帧的位移中位数，TW×TH 像素。用来把物体速度换成「相对地面」的速度，排除镜头晃动。"""
    out = np.zeros((len(grays), 2), np.float32)
    for k in range(len(grays) - 1):
        m = np.full(grays[k].shape, 255, np.uint8)
        if excl is not None: m[cv2.dilate(excl[k], np.ones((15, 15), np.uint8)) > 0] = 0
        p0 = cv2.goodFeaturesToTrack(grays[k], 200, 0.01, 8, mask=m)
        if p0 is None: continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(grays[k], grays[k + 1], p0, None, winSize=(21, 21), maxLevel=3)
        ok = st.reshape(-1) == 1
        if ok.sum() >= 6: out[k] = np.median((p1 - p0).reshape(-1, 2)[ok], axis=0)
    return out


def _ground_path(grays, p0, excl, r=60):
    """地面上一点（TW×TH 像素）逐帧的位置：只用这点周围、主体轮廓以外的特征点，主体自己动不会把它带走。"""
    pos = [np.float32(p0)]
    for k in range(len(grays) - 1):
        cur = pos[-1]
        m = np.zeros(grays[k].shape, np.uint8); cv2.circle(m, (int(cur[0]), int(cur[1])), r, 255, -1)
        if excl is not None: m[cv2.dilate(excl[k], np.ones((9, 9), np.uint8)) > 0] = 0
        p = cv2.goodFeaturesToTrack(grays[k], 60, 0.01, 5, mask=m)
        d = np.zeros(2, np.float32)
        if p is not None:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(grays[k], grays[k + 1], p, None, winSize=(21, 21), maxLevel=3)
            ok = st.reshape(-1) == 1
            if ok.sum() >= 4: d = np.median((p1 - p).reshape(-1, 2)[ok], axis=0)
        pos.append(cur + d)
    return pos


def _launch_from_object(m, subj, bg, lo, hi):
    """物体轮廓序列 → (逐帧可见, 逐帧质心, 逐帧面积, 起飞帧, 起飞速度, 峰值速度, 起飞依据)，都是 TW×TH 像素。
    起飞帧 = 相对背景的速度峰值往前倒到「这一下」的起点（物体被拉出画面后重新冲进来，重新出现的那一帧就是）；
    峰值前后 3 帧里如果物体和主体轮廓先接触、后分开，用分开那一帧（被叼着甩出去、被踢走）。"""
    n = len(m)
    area = np.array([(x > 0).sum() for x in m], np.float32)
    vis = area > 0.0012 * TW * TH
    c = np.array([np.argwhere(x > 0).mean(axis=0)[::-1] if v else (np.nan, np.nan) for x, v in zip(m, vis)], np.float32)
    v = np.full((n, 2), np.nan, np.float32)
    for k in range(n - 1):
        if vis[k] and vis[k + 1]: v[k] = c[k + 1] - c[k] - bg[k]
    sp = np.nan_to_num(np.hypot(v[:, 0], v[:, 1]))
    win = sp.copy(); win[:lo] = 0; win[hi + 1:] = 0
    kp = int(np.argmax(win)); peak = float(win[kp])
    L, why = kp, '速度峰值'
    while L - 1 >= lo and sp[L - 1] > 0.5 * peak: L -= 1
    if L > 0 and not vis[L - 1]: why = '出画蓄力后冲回画面'
    if subj is not None:
        ker = np.ones((7, 7), np.uint8)
        touch = [bool(vis[k] and ((cv2.dilate(m[k], ker) > 0) & (subj[k] > 0)).any()) for k in range(n)]
        for k in range(min(hi, L + 2), max(lo, L - 4) - 1, -1):
            if k >= 1 and touch[k - 1] and not touch[k] and vis[k]:
                L, why = k, '和主体接触后分开'; break
    vL = v[L] if not np.isnan(v[L]).any() else (v[kp] if not np.isnan(v[kp]).any() else np.float32([0, -1]))
    return vis, c, area, L, vL, peak, why


def _hit_from_subject(subj, grays, bg, p, lo, hi, r):
    """主体（人 / 动物）靠近 emoji 那部分身体的动作强度（相对背景的稠密光流，取 90 分位），在 [lo, hi] 里找峰值帧和这一下的方向。"""
    best = (0.0, None, None)
    yy, xx = np.mgrid[:TH, :TW]
    for k in range(lo, min(hi, len(grays) - 2) + 1):
        near = (subj[k] > 0) & ((xx - p[k][0]) ** 2 + (yy - p[k][1]) ** 2 < r * r)
        if near.sum() < 30: near = subj[k] > 0
        if near.sum() < 30: continue
        fl = cv2.calcOpticalFlowFarneback(grays[k], grays[k + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0) - bg[k]
        mag = np.hypot(fl[..., 0], fl[..., 1])[near]
        s = float(np.percentile(mag, 90))
        if s > best[0]:
            top = mag >= np.percentile(mag, 70)
            best = (s, k, fl[near][top].mean(axis=0))
    return best


def _scan_frames(clip, crop, zoom, fps):
    """整条素材按 fps 抽成 360×480 的 3:4 小图（和成片同一裁法、HDR 转 SDR），跑一遍开放词表检测（小物体 + 人 / 动物），按素材缓存。"""
    import json, os, subprocess, hashlib
    import perceive, render
    key = hashlib.md5(json.dumps([clip['path'], list(crop), zoom, fps]).encode()).hexdigest()[:12]
    d = os.path.expanduser(f'~/.cache/odd-vlog/a6_scan/{key}'); os.makedirs(d, exist_ok=True)
    if not os.path.exists(os.path.join(d, 'done')):
        vf = render.slot_vf(clip, 0, clip['duration'], list(crop), zoom, {}, 360, 480).replace(f'fps={FPS}', f'fps={fps}')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', clip['path'], '-vf', vf, '-q:v', '3', os.path.join(d, '%05d.jpg')], check=True)
        open(os.path.join(d, 'done'), 'w').close()
    paths = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith('.jpg')]
    dj = os.path.join(d, 'det.json')
    if not os.path.exists(dj):
        perceive.run_jobs([dict(op='detect', images=paths, out=dj, vocab=PROPS + LIVING, conf=0.12)], d)
    det = json.load(open(dj))
    return [det[p] for p in paths]


def _events(m, subj, grays, mg, pre_n=8):
    """一段 30fps 物体轮廓里所有像样的起飞事件 [(帧, 强度, 依据)]：
    物体在起飞前 pre_n 帧都完整在画面里（轮廓外框不碰 mg 以外的边，允许漏 1 帧），并且
      - 相对地面的速度突然变大（≥ 0.03 画宽 / 帧，且是前 3 帧平均的 2.5 倍以上），或
      - 和主体轮廓贴了至少 3 帧后分开、分开时在动（≥ 0.012 画宽 / 帧）：被叼着放下、被鼻子拱走、被脚踢开。"""
    n = len(m)
    vis = np.array([(x > 0).sum() > 0.0012 * TW * TH for x in m])
    ins, c = np.zeros(n, bool), np.full((n, 2), np.nan, np.float32)
    for k in range(n):
        if not vis[k]: continue
        ys, xs = np.nonzero(m[k] > 0)
        c[k] = (xs.mean(), ys.mean())
        ins[k] = xs.min() > mg * TW and xs.max() < (1 - mg) * TW and ys.min() > mg * TH and ys.max() < (1 - mg) * TH
    excl = m if subj is None else np.maximum(m, subj)
    bg = _bg_flow(grays, excl)
    sp = np.zeros(n, np.float32)
    for k in range(n - 1):
        if vis[k] and vis[k + 1]: sp[k] = float(np.hypot(*(c[k + 1] - c[k] - bg[k])))
    ker = np.ones((7, 7), np.uint8)
    touch = np.array([bool(subj is not None and vis[k] and ((cv2.dilate(m[k], ker) > 0) & (subj[k] > 0)).any()) for k in range(n)])
    out = []
    for L in range(pre_n, n - 2):
        if ins[L - pre_n:L].sum() < pre_n - 1 or not vis[L]: continue
        prev = sp[L - 3:L].mean()
        if sp[L] >= 0.03 * TW and sp[L] >= 2.5 * prev:
            out.append((L, float(sp[L] / TW), "突然加速"))
        elif touch[L - 3:L].all() and not touch[L] and not touch[min(n - 1, L + 1)] and sp[L] >= 0.012 * TW:
            out.append((L, float(sp[L] / TW * 1.6), "和主体贴着后分开"))
    return out


def find_kick_window(clip, need, kick=KICK_K / FPS, crop=(0.5, 0.45), zoom=1.0, motion=None, view=0.84, top=3, max_tries=3, win=3.0):
    """自动编排用：在一整条素材里给 A6 第 1 镜（emoji 盖在小物体上、物体被弄飞时 emoji 跟着飞出）找最好的入点。
    参数：clip = footage.json 里的一条素材；need = 这一镜要用的秒数；kick = 原片起飞拍点在镜内的秒数（30fps 第 14 帧）；
          crop / zoom = 计划里这一镜的裁切；motion = 模板这一镜的运镜曲线（slots[i].motion），给了就按成片里真正看到的画面（加运镜之后）判断物体在不在画内、
          离边多远；不给就按 view（成片看得到的中间比例，运镜一般放大约 1.18 倍，四边各裁掉约 8%）粗判。
    两步：
      1 粗扫：整条素材 15fps 抽帧做开放词表检测，小物体的框串成轨迹，按「轨迹长度 × 置信度 × 有没有挨着人或动物 × 框中心速度突增」预筛，只取前 max_tries 条做下一步（抠轮廓慢，约 30 秒一条）；
      2 细看：每条轨迹从它第一帧往后 win 秒按 30fps 解码，小物体和最近的人 / 动物各抠一遍轮廓逐帧跟住，找起飞事件（见 _events）：
         起飞前至少 8 帧物体完整在画面里，起飞是突然加速（被扔、被踢、被撞）或和主体贴着后分开（被叼着放下、被拱走）。
    入点 = 起飞时刻 − kick，起飞正好落在原片拍点；入点 ≥ 0、入点 + need ≤ 素材长度才算。
    分数 = 起飞速度 × 物体大小系数 × 起飞点离画面边的距离系数 × 有没有主体参与（1.5 倍），按分数排序。
    返回 [{clip, in, t_launch, label, by, speed, score, why}]（最多 top 个），没找到返回 []。粗扫和抠轮廓结果都有缓存。"""
    import perceive, render
    if not perceive.available(): return []
    fps = 15
    det = _scan_frames(clip, crop, zoom, fps)
    mg = (1 - view) / 2

    def inside(b): return b[0] > mg and b[1] > mg and b[2] < 1 - mg and b[3] < 1 - mg

    def near(b, a, pad=0.04): return not (b[2] < a[0] - pad or a[2] < b[0] - pad or b[3] < a[1] - pad or a[3] < b[1] - pad)
    # 粗扫：小物体的检测框按「最多隔 3 帧、中心挪动 ≤ 0.2 画宽」串成轨迹（瓶子 / 罐子 / 球常被认混，类别不分），每条轨迹从第一帧可信的框开始细看
    tracks, live = [], []
    for j, objs in enumerate(det):
        cand = [o for o in objs if o['label'] in PROPS and o['conf'] >= 0.15 and 0.0015 <= layers._area(o['box']) <= 0.1]
        used = set()
        for tr in live:
            ol = tr[-1][1]['box']; cl = ((ol[0] + ol[2]) / 2, (ol[1] + ol[3]) / 2)
            dd = [(math.hypot((o['box'][0] + o['box'][2]) / 2 - cl[0], (o['box'][1] + o['box'][3]) / 2 - cl[1]), i) for i, o in enumerate(cand) if i not in used]
            if dd and min(dd)[0] <= 0.2: i = min(dd)[1]; tr.append((j, cand[i])); used.add(i)
        for i, o in enumerate(cand):
            if i not in used and o['conf'] >= 0.2 and inside(o['box']): tr = [(j, o)]; tracks.append(tr); live.append(tr)
        live = [tr for tr in live if j - tr[-1][0] <= 3]
    seeds = []
    for tr in tracks:
        j0, o = tr[0]; t = j0 / fps
        if len(tr) < 4 or t + win > clip['duration'] + 0.5: continue
        alive = [a for a in det[j0] if a['label'] in LIVING and a['conf'] >= 0.3]
        near_any = any(near(x['box'], a['box']) for j, x in tr for a in det[j] if a['label'] in LIVING and a['conf'] >= 0.3)
        cs = [((x['box'][0] + x['box'][2]) / 2, (x['box'][1] + x['box'][3]) / 2, j) for j, x in tr]
        jumps = [math.hypot(b[0] - a[0], b[1] - a[1]) / (b[2] - a[2]) for a, b in zip(cs, cs[1:])]
        jmp = max((v - np.mean(jumps[max(0, i - 3):i] or [v]) for i, v in enumerate(jumps)), default=0.0)     # 框中心速度的最大突增（便宜的预筛）
        sc = len(tr) * np.mean([x['conf'] for _, x in tr]) * (1.5 if near_any else 1.0) * (1 + 20 * max(0.0, jmp))
        subj_o = max(alive, key=lambda a: layers._area(a['box'])) if alive else None
        seeds.append((sc, t, o, subj_o))
    tries = sorted(seeds, key=lambda s: -s[0])[:max_tries]
    Kf = int(round(kick * FPS))
    mats = render.motion_matrices(motion, Kf + 30, TW, TH) if motion else None

    def disp(i_slot, x, y):                                    # 原始画面像素 → 成片画面（加运镜后）的 0-1 坐标
        if mats is None: return ((x / TW - 0.5) / view + 0.5, (y / TH - 0.5) / view + 0.5)
        A = np.asarray(mats[min(max(i_slot, 0), len(mats) - 1)])
        return ((A[0, 0] * x + A[0, 1] * y + A[0, 2]) / TW, (A[1, 0] * x + A[1, 1] * y + A[1, 2]) / TH)

    def shown(m, L):
        """起飞前 8 帧物体外框完整在成片画面里（允许漏 1 帧），起飞后 1 帧中心还在画里；返回起飞点离最近画边的距离（0-1），不合格返回 None。"""
        miss = 0
        for i in range(L - 8, L + 2):
            ys, xs = np.nonzero(m[i] > 0)
            if len(xs) < 20: miss += 1; continue
            pts = [disp(i - L + Kf, x, y) for x, y in ((xs.min(), ys.min()), (xs.max(), ys.max()), (xs.mean(), ys.mean()))]
            ok = all(0.02 < v < 0.98 for p in pts[:2] for v in p) if i <= L else all(0 < v < 1 for v in pts[2])
            miss += not ok
        if miss > 1: return None
        ys, xs = np.nonzero(m[L] > 0)
        cx, cy = disp(Kf, xs.mean(), ys.mean())
        return min(cx, 1 - cx, cy, 1 - cy)
    res = []
    for sc, t0, o, subj_o in tries:
        n = int(round(min(win, clip['duration'] - t0) * FPS))
        frames = render.decode_slot(clip, t0, n, list(crop), zoom, {}, TW, TH)
        boxes = [o['box']] + ([subj_o['box']] if subj_o else [])
        ms = _sam_track(frames, boxes)
        if ms[0] is None: continue
        for L, s, why in _events(ms[0], ms[1] if subj_o else None, _grays(frames), 0.0):
            t_l = t0 + L / FPS
            t_in = round(t_l - kick, 3)
            if t_in < 0 or t_in + need > clip['duration']: continue
            edge = shown(ms[0], L)
            if edge is None: continue
            area = float((ms[0][L] > 0).mean())
            size = min(1.0, area / 0.004) * (1.0 if area < 0.06 else 0.6)
            by = subj_o['label'] if subj_o and why.startswith('和主体') else None
            score = s * size * min(1.0, edge / 0.2) * (1.5 if by else 1.0)
            res.append(dict(clip=clip['id'], **{'in': t_in}, t_launch=round(t_l, 3), label=o['label'], by=by, speed=round(s, 4),
                            score=round(score, 4), edge=round(edge, 3),
                            why=f"{o['label']}{('被' + by + '弄开' if by else '')}：{why}，起飞前 8 帧完整在画面里，起飞点离画边 {edge:.2f}，速度 {s:.3f} 画宽/帧"))
    res.sort(key=lambda r: -r['score'])
    out = []
    for r in res:
        if all(abs(r['t_launch'] - x['t_launch']) > 0.3 for x in out): out.append(r)
    return out[:top]


EXIT = [0.10, 0.26, 0.46, 0.68, 0.92, 1.3]          # 第 3 镜退场最后 6 帧走完的比例（1 = 脸心到画面边、出画一半）（原片 60f102-110：被手挡住时跳到 (0.41,0.66) → (0.34,0.67) → (0.21,0.80) → (0.13,0.94) 出画一半）


class EmojiKick(Track):
    NEEDS = {2: {'fg': {'labels': ['hand', 'person', 'cup', 'drink cup', 'bottle']}}}
    DETECT = {0: PROPS + LIVING, 1: ['stop sign', 'street sign', 'traffic light', 'shop sign', 'poster', 'billboard']}
    D0, D2, D3 = 0.089, 0.20, 0.37          # 脸宽占画宽：第 1 镜 96px/1080（审计 f0-13）、路牌 225px、地板 400px

    def __init__(self, spec, env):
        super().__init__(spec, env)
        self.state = {}

    def slot_ready(self, ctx, rel):
        st = self.state; W_, H_ = self.w, self.h
        from render import track
        if rel == 0:
            self._plan_shot1(ctx)
        elif rel == 1:
            signs = [o for o in (self.found.get(1) or []) if _ok_box(o['box'], 0.06)]
            signs.sort(key=lambda o: math.hypot((o['box'][0] + o['box'][2]) / 2 - 0.63, (o['box'][1] + o['box'][3]) / 2 - 0.48))
            if signs:
                b = signs[0]['box']; c = _box_center(b, W_, H_); tw = min(0.3, max(self.D2, (b[2] - b[0]) * 1.1)) * W_
            else:
                c = (0.63 * W_, 0.46 * H_); tw = self.D2 * W_
            st['path1'] = _clamp_path(track(ctx.frames, 2, c, 60 * self.S), tw * 0.65, W_, H_)
            st['tw'] = tw
        elif rel == 2:
            fa = self.spec.get('floor_at') or _floor_point(ctx.frames[0])
            x0, y0 = fa[0] * W_, fa[1] * H_; q = 0.08 * W_
            st['quads2'] = layers.plane_track(ctx.frames, [(x0 - q, y0 - q), (x0 + q, y0 - q), (x0 + q, y0 + q), (x0 - q, y0 + q)], 0)
            st['last2'] = math.ceil((self.t1 - ctx.s['t0']) * FPS - 1e-6) - 1          # 本镜最后一个画 emoji 的帧

    def draw(self, ctx, rel, k, t, top, behind):
        st = self.state; W_, H_ = self.w, self.h
        if rel == 0 and 'L' in st:
            self._draw_shot1(ctx, k, top)
        elif rel == 1 and 'path1' in st:
            f60 = 50 + 2 * k
            tgt = st['path1'][min(k, len(st['path1']) - 1)]
            tw = st['tw']
            start = (0.24 * W_, 0.43 * H_)
            jel = _jelly(hearts_face(f60, tw, rim=0.07), t * 1.2)
            if k < 2:
                # 两帧飞完（原片 60f50 中心 x45%、宽 9.3%，60f52 x61%、宽 16%），单侧横向拖影，拖尾长 0.6 / 0.35 个脸宽（原片 60f50 脸还认得出，主要是心被拉成横条）
                u, s = [(0.54, 0.45), (0.95, 0.77)][k]
                p = (start[0] + (tgt[0] - start[0]) * u, start[1] + (tgt[1] - start[1]) * u)
                img = jel.resize((max(1, int(jel.width * s)), max(1, int(jel.height * s))), Image.BILINEAR)
                L = [0.6, 0.35][k] * tw * s
                vx, vy = tgt[0] - start[0], tgt[1] - start[1]; vn = math.hypot(vx, vy) or 1
                paste(top, _line_blur(img, vx / vn * L, vy / vn * L, one_sided=True), p)
            else:
                over = 1 + 0.02 * math.exp(-(k - 2) / 2)                    # 落定约 2% 过冲，几帧回落（原片 60f53-60 宽 229→225）
                paste(top, jel, tgt, sx=over, sy=over)
        elif rel == 2 and 'quads2' in st:
            qs = st['quads2']
            q = qs[min(k, len(qs) - 1)]
            c = np.mean(q, axis=0)
            ang = math.degrees(math.atan2(q[1][1] - q[0][1], q[1][0] - q[0][0]))
            img = hearts_face(2 * k, self.D3 * W_)
            ks = st['last2'] - len(EXIT)
            if k > ks:
                # 退场：原片 60f104 起镜头急转，emoji 跟地面滑向左下，60f110 出画一半；这里最后 6 帧沿左下推出画面，绝不硬切消失
                q9 = np.mean(qs[min(max(ks, 0), len(qs) - 1)], axis=0)
                dvec = np.array([-0.7, 0.72])
                dist = max(0.1 * W_, min(q9[0] / 0.7, (H_ - q9[1]) / 0.72))
                i = min(len(EXIT) - 1, k - ks - 1)
                c = q9 + (c - q9) * 0.3 + dvec * dist * EXIT[i]
                step = dvec * dist * (EXIT[i] - (EXIT[i - 1] if i else 0.0))
                img = _line_blur(img, step[0] * 0.08, step[1] * 0.08)      # 原片 60f106-110 退场时 emoji 仍基本清楚
            self._screen(ctx, k, behind, img, c, ang)

    def _plan_shot1(self, ctx):
        """第 1 镜：判断 emoji 被什么弄飞（三档见上方说明），算好起飞帧、起飞前每帧的位置和形变、起飞后的世界坐标飞行线。"""
        st = self.state; W_, H_, n = self.w, self.h, ctx.n
        sxy = np.float32([W_ / TW, H_ / TH])                     # 分析坐标 → 画面坐标
        K = min(int(round(self.spec.get('kick', KICK_K / FPS) * FPS)), n - 6)
        whip = [k for k in range(n) if ctx.mats is not None and getattr(ctx.mats[min(k, len(ctx.mats) - 1)], 'blur', 0) > 0]
        lo = max(3, K - 6)                                        # 起飞帧允许的范围：离原片拍点不太远，后面还要留 5 帧飞，
        hi = min(n - 6, (whip[0] if whip else n) - 2)             # 速度、光流只在甩镜之前量（甩镜帧是合成的运镜，量出来的全是假动作）
        D0 = self.D0 * W_

        def disp_box(b):                                          # 首帧检测框（原始画面）→ 本镜画面（已加运镜）
            p0, p1 = _mat_pt(ctx, 0, (b[0] * W_, b[1] * H_)), _mat_pt(ctx, 0, (b[2] * W_, b[3] * H_))
            return [round(min(max(v, 0.0), 1.0), 4) for v in (p0[0] / W_, p0[1] / H_, p1[0] / W_, p1[1] / H_)]
        objs = self.found.get(0) or []
        cands = [o for o in objs if o['label'] in PROPS and o['conf'] >= 0.2 and layers._area(o['box']) < 0.15][:2]
        b0 = self.spec.get('prop_box0')                          # 编排时在素材索引里认准的起飞物体（本镜第一帧的框），优先跟它
        if b0:
            cands = [dict(label=self.spec.get('prop_label', 'bottle'), conf=1.0, box=b0)] + [o for o in cands if layers.box_in(o['box'], b0) < 0.5][:1]
        living = [o for o in objs if o['label'] in LIVING and o['conf'] >= 0.3 and layers._area(o['box']) > 0.004]
        subj_o = max(living, key=lambda o: o['conf'] ** 0.5 * layers._area(o['box']) ** 0.5) if living else None
        masks = _sam_track(ctx.frames, [disp_box(o['box']) for o in cands] + ([disp_box(subj_o['box'])] if subj_o else []))
        subj = masks[-1] if subj_o else None
        grays = _grays(ctx.frames)
        got = [m for m in masks if m is not None]
        excl = np.maximum.reduce(got) if got else None
        bg = _bg_flow(grays, excl)
        msg = ''
        mode = int(self.spec.get('launch', 0))                    # 模板 / 计划 hook 里可写 launch: 1/2/3 指定分支，0 = 自动
        # ---- 1 跟物体 ----
        best = None
        for o, m in zip(cands if mode in (0, 1) else [], masks):
            if m is None or (m[0] > 0).sum() < 0.0012 * TW * TH: continue
            r = _launch_from_object(m, subj, bg, lo, hi)
            # 先用和 find_kick_window 同一套事件判断（起飞前 8 帧完整在画面里的突然加速 / 和主体分开），离拍点近的优先；找不到再退回速度峰值
            ev = [e for e in _events(m, subj, grays, 0.0, pre_n=min(8, lo)) if lo <= e[0] <= hi]
            if ev:
                L, s, why = max(ev, key=lambda e: e[1] / (1 + 0.15 * abs(e[0] - K)))
                vis, c = r[0], r[1]
                vL = (c[L + 1] - c[L] - bg[L]) if vis[L + 1] else r[4]
                r = (vis, c, r[2], L, vL, s * TW, why)
            elif b0 and o is cands[0] and 'kick' in self.spec:
                # 编排时素材档案和索引都认准了这个物体在这一刻被弄飞，抠图上量不出突然加速（物体小、被狗身挡住）也按编排的时刻起飞
                vis, c = r[0], r[1]
                L = min(max(K, lo), hi)
                vL = (c[L + 1] - c[L] - bg[L]) if L + 1 < len(vis) and vis[L] and vis[L + 1] else r[4]
                r = (vis, c, r[2], L, vL, max(r[5], 0.04 * TW), '编排认准的起飞时刻')
            elif r[5] < 0.04 * TW: continue
            if best is None or r[5] > best[1][5]: best = (o, r)
        pre = []                                                  # 起飞前每帧：(画面位置, 脸宽, 离画面边的最小余量（脸宽倍数，None = 不限，跟物体出画）)
        if best:
            o, (vis, c, area, L, vL, peak, why) = best
            # emoji 盖在物体上：物体在画面里就贴着它的质心；物体出画（被拿走、被拽出去蓄力）emoji 跟着一起出画，物体冲回来时一起回来
            Dk, last, vlast = D0, None, np.zeros(2, np.float32)
            for k in range(L):
                if vis[k]:
                    dk = min(0.15 * W_, max(D0, 0.62 * math.sqrt(area[k] * sxy[0] * sxy[1])))
                    Dk = dk if last is None else Dk * 0.6 + dk * 0.4
                    if k + 1 < len(vis) and vis[k + 1]: vlast = (c[k + 1] - c[k]) * sxy
                    last = c[k] * sxy
                else:
                    last = last + vlast + bg[k - 1] * sxy          # 画外沿最后的速度继续走（跟着镜头），贴图被画面边裁掉
                pre.append((last.copy(), Dk, None))
            P0 = c[L] * sxy if vis[L] else last
            d = vL / (np.hypot(*vL) or 1)
            if d[1] > -0.35:                                      # 物体贴地滑走 / 往下掉：emoji 顺着这个方向被弹起来（原片球被踢后也是斜向上飞）
                d = np.float32([d[0], min(d[1], 0.0) - 0.45]); d = d / np.hypot(*d)
            st['pose'] = ('yank', math.degrees(math.atan2(d[1], d[0])))
            st['D_L'] = Dk
            msg = f"分支 1 跟物体（{o['label']}）：起飞第 {L} 帧，依据 = {why}，相对地面速度峰值 {peak * sxy[0]:.0f}px/帧，方向 ({d[0]:.2f}, {d[1]:.2f})"
        # ---- 2 被主体碰飞 ----
        if not best and mode in (0, 2) and subj is not None and (subj[0] > 0).sum() > 200:
            ys, xs = np.nonzero(subj[0] > 0)
            yb = np.percentile(ys, 97); band = xs[ys > yb - 0.2 * (ys.max() - ys.min())]
            Dt = D0 / sxy[0]
            side = 1 if xs.mean() < TW / 2 else -1                # 放在主体朝画面中间的那一侧脚边
            x = band.max() + 0.7 * Dt if side > 0 else band.min() - 0.7 * Dt
            p0 = (min(max(x, 0.6 * Dt), TW - 0.6 * Dt), min(max(yb - 0.45 * Dt, 0.6 * Dt), TH - 0.6 * Dt))
            path = _ground_path(grays, p0, subj)
            s, Hk, dv = _hit_from_subject(subj, grays, bg, path, lo - 1, hi - 1, 0.2 * TW + Dt)
            if Hk is not None and s >= 0.008 * TW:
                L = Hk + 1
                pre = [(path[k] * sxy, D0, 0.5) for k in range(L)]
                P0 = path[L] * sxy
                d = dv / (np.hypot(*dv) or 1); d = np.float32([d[0], -0.5 * abs(d[1]) - 0.8]); d = d / np.hypot(*d)       # 横向顺着这一下的动作，一律往上挑
                st['pose'] = ('hit', math.degrees(math.atan2(d[1], d[0])))
                st['D_L'] = D0
                msg = f"分支 2 被{subj_o['label']}碰飞：emoji 在它脚边地面，第 {Hk}→{L} 帧靠近 emoji 的身体动作最大（光流 {s * sxy[0]:.0f}px/帧），方向 ({d[0]:.2f}, {d[1]:.2f})"
        # ---- 3 自己蹦走 ----
        if not msg:
            at = self.spec.get('ball_at', [0.27, 0.72])
            path = _ground_path(grays, (at[0] * TW, at[1] * TH), excl)
            L = K
            pre = [(path[k] * sxy, D0, 0.5) for k in range(L)]
            P0 = path[L] * sxy
            d = np.float32([0.33, -0.94])
            st['pose'] = ('jump', -90.0)
            st['D_L'] = D0
            msg = f"分支 3 自己蹦走：没找到在动的小物体{'和主体' if subj is None else '，主体动作不够大'}，第 {K - 3}-{K - 1} 帧压扁蓄力、第 {K} 帧起跳"
        # ---- 起飞后的飞行线（世界坐标 = 去掉运镜） ----
        def inv(k, p):
            if ctx.mats is None: return np.float64(p)
            return cv2.invertAffineTransform(np.asarray(ctx.mats[min(k, len(ctx.mats) - 1)], np.float64)) @ np.float64([p[0], p[1], 1])
        P0w = inv(L, P0); P2w = inv(n - 1, (FLY_END[0] * W_, FLY_END[1] * H_))
        dw = inv(L, P0 + d * 100) - P0w; dw /= (np.hypot(*dw) or 1)
        P1w = P0w + dw * max(0.25 * W_, 0.6 * float(np.hypot(*(P2w - P0w))))
        st.update(L=L, pre=pre, P0=P0, Pw=(P0w, P1w, P2w), K=K)
        tail = '' if abs(L - K) <= 1 else f"；离原片拍点第 {K} 帧差 {L - K:+d} 帧，建议本镜入点改为 {ctx.ps['in'] + (L - K) / FPS:.2f}s"
        print(f'开场 A6 起飞动机：{msg}{tail}', flush=True)

    def _fly_pos(self, ctx, k):
        st = self.state; L, n = st['L'], ctx.n
        s = min(1.0, max(0.0, (k - L) / max(1, n - 1 - L))); u = 1 - (1 - s) ** 2.2
        P0w, P1w, P2w = st['Pw']
        pw = (1 - u) ** 2 * P0w + 2 * u * (1 - u) * P1w + u * u * P2w
        return np.float64(_mat_pt(ctx, k, pw)), s

    def _draw_shot1(self, ctx, k, top):
        st = self.state; W_, H_, n, L = self.w, self.h, ctx.n, st['L']
        f60 = 28 * k / max(1, L) if k <= L else 28 + 20 * (k - L) / max(1, n - 1 - L)       # 表情动画：起飞帧对齐原片 60f28，镜尾对齐 60f48
        f60 = round(f60 * 2) / 2

        def clampp(p, D, m):
            return (min(max(p[0], m * D), W_ - m * D), min(max(p[1], m * D), H_ - m * D))
        kind, pang = st['pose']
        if k < L:
            p, D, mrg = st['pre'][k]
            img = hearts_face(f60, D)
            if kind == 'jump' and k >= L - 3:
                # 自己蹦：起跳前 3 帧压扁蓄力，脚底贴地（锚点在脸底）
                q = (k - (L - 3) + 1) / 3
                paste(top, img, (p[0], p[1] + D / 2), sx=1 + 0.28 * q, sy=1 - 0.3 * q, anchor=(0.5, 0.5 + 0.5 / 2.3))
                return
            paste(top, img, p if mrg is None else clampp(p, D, mrg))
            return
        D_L = st['D_L']
        if k == L:
            # 起飞那一帧：被拽 / 被碰 / 起跳的姿势，还在原地（物体、身体就在旁边，看得出是被什么弄飞的）
            img = hearts_face(f60, D_L)
            img = {'yank': lambda: _stretch(img, pang, 1.3, 0.82), 'hit': lambda: _stretch(img, pang, 0.72, 1.22),
                   'jump': lambda: _stretch(img, -90, 1.32, 0.8)}[kind]()
            paste(top, img, st['P0'] if kind == 'yank' else clampp(st['P0'], D_L, 0.3))
            return
        p, s = self._fly_pos(ctx, k); pp, _ = self._fly_pos(ctx, k - 1)
        D = D_L + (max(D_L, 0.12 * W_) - D_L) * s
        # 自转：ease-out，最后一帧正好转满 720° 停下、不糊，切到歪头脸；模糊弧取本帧转角的 0.3、上限 30°（原片转着时心仍是饱和的红块，五官抹成短弧）
        ang = 720 * (1 - (1 - s) ** 2)
        arc = min(30.0, 0.3 * 1440 * (1 - s) / max(1, n - 1 - L))
        img = _spin_blur(hearts_face(f60, D), ang, arc if s < 1 else 0)
        if s < 1: img = _line_blur(img, (p[0] - pp[0]) * 0.2, (p[1] - pp[1]) * 0.2)       # 沿飞行方向的轻微拖影
        paste(top, img, clampp(p, D, 0.5 * min(1.0, s / 0.3)) if k < n - 1 else p)       # 刚起飞可以还在画面边上，之后收进画面

    def _screen(self, ctx, k, behind, img, c, ang):
        """第 3 镜：emoji 乘 0.65 后滤色（Screen）叠到地板上，地板纹理和落叶透过 emoji 可见（原片 60f92 木板缝穿过整张脸，脸色中位 (160,130,41)）。
        结果按原 alpha 写进 behind 层，等价于 out = F + a·(E − E·F)；前景的手和杯子仍压在上面。"""
        tmp = Image.new('RGBA', behind.size, (0, 0, 0, 0))
        paste(tmp, img, c, ang)
        bb = tmp.getbbox()
        if not bb: return
        x0, y0, x1, y1 = bb
        e = np.array(tmp.crop(bb)).astype(np.float32) / 255
        F = ctx.frames[k][y0:y1, x0:x1].astype(np.float32) / 255
        # 原片地板很暗（亮度约 0.15），滤色正好压成场景亮度；亮地面上滤色会把 emoji 洗白，按地面亮度逐渐退回普通贴（不压暗）
        if 'wgt' not in self.state:                  # 按本镜第一帧 emoji 底下的地面定一次，整镜不变（中途扫过的深色物体不让它忽明忽暗）
            lum = float(np.average(F.mean(axis=2), weights=e[..., 3] + 1e-3))
            self.state['wgt'] = min(1.0, max(0.0, (0.36 - lum) / 0.18))
        wgt = self.state['wgt']
        E = e[..., :3] * (0.95 - 0.30 * wgt)
        col = E * (1 - wgt) + (1 - (1 - E) * (1 - F)) * wgt
        behind.alpha_composite(Image.fromarray((np.dstack([col, e[..., 3:4]]) * 255 + 0.5).clip(0, 255).astype(np.uint8), 'RGBA'), (x0, y0))

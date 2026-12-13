"""ODD 叠加元素：手绘涂鸦贴纸、开场钩子、歌词/署名文字、边框。全部用代码画，逐帧返回 RGBA 图层。

坐标约定：画布 1080×1440；at=(x, y) 是 0-1 的相对坐标；t 是元素出现后经过的秒数。
「手绘抖动」：每 3 帧换一次随机种子重画（约 10fps），模仿逐帧手绘的线条在抖。
"""
import math, random
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from common import W, H, FPS, find_font

SS = 2                     # 超采样倍数，画完缩回去做抗锯齿
YELLOW = (255, 200, 30, 255)
WHITE = (255, 255, 255, 255)
INK = (25, 25, 25, 255)

_fonts = {}


# 合集字体（.ttc）按名字挑子字体，不按序号：同一个文件在不同系统版本里子字体顺序会变
TTC_STYLE = {
    'bold': ('PingFang SC', 'Semibold'),
    'regular': ('PingFang SC', 'Regular'),
    'latin': ('Avenir Next', 'Heavy Italic'),
    'latin_thin': ('Avenir Next', 'Italic'),
    'serif_caps': ('Copperplate', 'Bold'),
}


def font(kind, size):
    # 每类先列 Mac 字体，再列 Linux里的字体
    names = {
        'regular': ('PingFang.ttc', 'STHeiti Light.ttc', 'NotoSansCJK*-Regular.tt*', 'NotoSansSC-Regular*', 'wqy-microhei.ttc'),
        'bold': ('PingFang.ttc', 'STHeiti Medium.ttc', 'NotoSansCJK*-Bold.tt*', 'NotoSansCJK*Bold*', 'NotoSansSC-Bold*',
                 'SourceHanSans*Bold*', 'wqy-microhei.ttc'),
        'hand': ('Hanzipen.ttc', 'Hannotate.ttc', 'LXGWWenKai-Regular.ttf', 'LXGWWenKai*', 'Kaiti.ttc', 'NotoSerifCJK*'),
        'serif': ('Songti.ttc', 'NotoSerifCJK*'),
        'latin': ('Avenir Next.ttc', 'Montserrat-BlackItalic.ttf', 'Montserrat-ExtraBoldItalic.ttf', 'Montserrat*Italic*',
                  'TikTokSans*Bold*', 'DejaVuSans-BoldOblique.ttf', 'Helvetica.ttc'),
        'latin_thin': ('Avenir Next.ttc', 'Montserrat-LightItalic.ttf', 'Montserrat-Italic.ttf', 'DejaVuSans-Oblique.ttf', 'Helvetica.ttc'),
        'serif_caps': ('Copperplate.ttc', 'Cinzel*', 'DejaVuSerif-Bold.ttf', 'Times.ttc'),
        'condensed': ('DIN Condensed Bold.ttf', 'Impact.ttf', 'Oswald*', 'BebasNeue*', 'DejaVuSansCondensed-Bold.ttf'),
    }[kind]
    key = (kind, size)
    if key not in _fonts:
        path = find_font(*names)
        f = None
        if path.endswith('.ttc') and kind in TTC_STYLE:
            for i in range(32):
                try: c = ImageFont.truetype(path, size, index=i)
                except Exception: break
                if c.getname() == TTC_STYLE[kind]: f = c; break
                if f is None and c.getname()[0] == TTC_STYLE[kind][0]: f = c      # 同家族没有这个字重就先拿第一个兜底
        _fonts[key] = f or ImageFont.truetype(path, size)
        try:                                   # 可变字重字体（如 Linux 上的 Montserrat）拉到最粗
            axes = _fonts[key].get_variation_axes()
            _fonts[key].set_variation_by_axes([a['maximum'] if kind not in ('hand', 'latin_thin') else a['default'] for a in axes])
        except Exception:
            pass
    return _fonts[key]


def ease_out_back(x):
    c1, c3 = 1.70158, 2.70158
    x = min(max(x, 0), 1)
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def pop(t, dur=0.18):
    """弹出缩放：0 → 1.1 → 1。"""
    return max(0.0, ease_out_back(t / dur)) if t < dur else 1.0


def canvas(w, h):
    return Image.new('RGBA', (w * SS, h * SS), (0, 0, 0, 0))


def finish(im, w, h):
    return im.resize((w, h), Image.LANCZOS)


def jitter(pts, rng, amp):
    return [(x + rng.gauss(0, amp), y + rng.gauss(0, amp)) for x, y in pts]


def stroke(d, pts, fill, width, outline=None, ow=0):
    if outline:
        d.line(pts, fill=outline, width=width + ow * 2, joint='curve')
        for x, y in (pts[0], pts[-1]):
            r = (width + ow * 2) / 2
            d.ellipse([x - r, y - r, x + r, y + r], fill=outline)
    d.line(pts, fill=fill, width=width, joint='curve')
    for x, y in (pts[0], pts[-1]):
        r = width / 2
        d.ellipse([x - r, y - r, x + r, y + r], fill=fill)


def seed_of(t, base=0):
    return base * 1000 + int(t * FPS) // 3


# ------------------------------------------------------------------ 涂鸦贴纸
# 每个函数返回 (RGBA 图, 锚点在图里的位置)；锚点 = 被贴主体的位置（例如头顶）

def d_burst_lines(t, size=170, color=YELLOW, n=4, seed=1):
    """主体头顶一圈楔形放射短线（ODD 最常用的「注意看」）。"""
    s = size * SS
    im = canvas(size, size); d = ImageDraw.Draw(im)
    rng = random.Random(seed_of(t, seed))
    k = pop(t)
    cx, cy = s / 2, s * 0.85
    for i in range(n):
        a = math.radians(-150 + i * (120 / (n - 1)))
        r0, r1 = s * 0.18 * k, s * (0.18 + 0.27 * k)
        wdt = s * 0.05
        x0, y0 = cx + r0 * math.cos(a), cy + r0 * math.sin(a)
        x1, y1 = cx + r1 * math.cos(a), cy + r1 * math.sin(a)
        nx, ny = -math.sin(a) * wdt, math.cos(a) * wdt
        poly = jitter([(x0, y0), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny)], rng, s * 0.006)
        d.polygon(poly, fill=color, outline=None)
    return finish(im, size, size), (0.5, 0.85)


def d_white_ticks(t, size=120, seed=2):
    """三根带深色描边的白色小三角（便签角、玩偶头侧的「啪」）。"""
    s = size * SS
    im = canvas(size, size); d = ImageDraw.Draw(im)
    rng = random.Random(seed_of(t, seed)); k = pop(t)
    cx, cy = s * 0.2, s * 0.8
    for i, a in enumerate((-80, -45, -10)):
        a = math.radians(a)
        r0, r1 = s * 0.2 * k, s * 0.62 * k
        wdt = s * 0.06
        x0, y0 = cx + r0 * math.cos(a), cy + r0 * math.sin(a)
        x1, y1 = cx + r1 * math.cos(a), cy + r1 * math.sin(a)
        nx, ny = -math.sin(a) * wdt, math.cos(a) * wdt
        poly = jitter([(x0, y0), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny)], rng, s * 0.005)
        d.polygon(poly, fill=WHITE, outline=INK, width=max(2, int(s * 0.012)))
    return finish(im, size, size), (0.2, 0.8)


def d_surprise_lines(t, size=150, seed=3):
    """三道黄色短竖线（惊讶）。"""
    s = size * SS
    im = canvas(size, size); d = ImageDraw.Draw(im)
    rng = random.Random(seed_of(t, seed)); k = pop(t)
    for i, (dx, ang) in enumerate(((-0.25, -20), (0, 0), (0.25, 20))):
        a = math.radians(-90 + ang)
        cx, cy = s * (0.5 + dx * 0.9), s * 0.78
        L = s * 0.32 * k
        pts = jitter([(cx, cy), (cx + L * math.cos(a), cy + L * math.sin(a))], rng, s * 0.006)
        stroke(d, pts, YELLOW, int(s * 0.055))
    return finish(im, size, size), (0.5, 0.85)


def _text_layer(text, fnt, fill, ow, outline):
    tmp = Image.new('RGBA', (10, 10)); dd = ImageDraw.Draw(tmp)
    x0, y0, x1, y1 = dd.textbbox((0, 0), text, font=fnt, stroke_width=ow)
    im = Image.new('RGBA', (x1 - x0 + 8, y1 - y0 + 8), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((4 - x0, 4 - y0), text, font=fnt, fill=fill, stroke_width=ow, stroke_fill=outline)
    return im


def d_question(t, size=150, seed=4, color=WHITE, text='?'):
    """手写问号，从小长大弹出、轻微晃动。"""
    k = pop(t, 0.22)
    rng = random.Random(seed_of(t, seed))
    lay = _text_layer(text, font('hand', int(size * 0.8)), color, int(size * 0.05), INK)
    lay = lay.rotate(rng.uniform(-6, 6) + 8, expand=True, resample=Image.BICUBIC)
    sc = max(0.05, k)
    lay = lay.resize((max(1, int(lay.width * sc)), max(1, int(lay.height * sc))), Image.LANCZOS)
    im = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    im.alpha_composite(lay, ((size - lay.width) // 2, max(0, size - lay.height - 4)))
    return im, (0.5, 1.0)


def d_qqq(t, size=200, seed=5):
    """三个大小不一的空心问号依次弹出。"""
    im = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    for i, (fx, fs) in enumerate(((0.18, 0.55), (0.5, 0.75), (0.82, 0.6))):
        ti = t - i * 0.12
        if ti <= 0: continue
        q, _ = d_question(ti, int(size * fs * 0.8), seed + i, color=(255, 170, 40, 255))
        im.alpha_composite(q, (int(size * fx - q.width / 2), size - q.height))
    return im, (0.5, 1.0)


def _anger_mark(d, cx, cy, r, w, rng):
    """漫画「💢」：四段弧，每段以斜角外侧为圆心、凸向中心。"""
    for q in range(4):
        a = math.radians(45 + 90 * q)
        ox, oy = cx + r * 1.05 * math.cos(a), cy + r * 1.05 * math.sin(a)
        back = a + math.pi
        pts = [(ox + r * 0.72 * math.cos(back + u), oy + r * 0.72 * math.sin(back + u))
               for u in np.linspace(-math.radians(48), math.radians(48), 9)]
        pts = jitter(pts, rng, r * 0.015)
        stroke(d, pts, (232, 52, 48, 255), w, outline=WHITE, ow=max(2, int(w * 0.45)))     # 红色「💢」


def d_anger(t, size=200, seed=6):
    """生气符号 1 个 → 2 个 → 3 个依次弹出并轻微抖动。"""
    s = size * SS
    im = canvas(size, size); d = ImageDraw.Draw(im)
    rng = random.Random(seed_of(t, seed))
    for i, (fx, fy, fr) in enumerate(((0.5, 0.62, 0.2), (0.22, 0.4, 0.14), (0.78, 0.36, 0.15))):
        ti = t - i * 0.2
        if ti <= 0: continue
        k = pop(ti)
        _anger_mark(d, s * fx, s * fy, s * fr * k, int(s * 0.03), rng)
    return finish(im, size, size), (0.5, 0.95)


def d_scribble(t, size=220, seed=7, color=WHITE):
    """思绪乱麻团：一团乱线 + 三个小圆点连到头顶，线条逐帧重画在抖。"""
    s = size * SS
    im = canvas(size, size); d = ImageDraw.Draw(im)
    rng = random.Random(seed_of(t, seed))
    k = pop(t, 0.2)
    cx, cy, R = s * 0.5, s * 0.36, s * 0.24 * k
    pts = []
    for j in range(70):
        a = j * 0.55 + rng.uniform(-0.2, 0.2)
        rr = R * (0.35 + 0.65 * rng.random())
        pts.append((cx + rr * math.cos(a), cy + rr * 0.75 * math.sin(a)))
    if R > 2:
        stroke(d, pts, color, max(2, int(s * 0.012)), outline=(0, 0, 0, 90), ow=max(1, int(s * 0.004)))
        for j, (fx, fy, fr) in enumerate(((0.5, 0.66, 0.03), (0.5, 0.78, 0.022), (0.5, 0.88, 0.015))):
            x, y, r = s * fx + rng.gauss(0, s * 0.003), s * fy, s * fr * k
            d.ellipse([x - r, y - r, x + r, y + r], fill=color, outline=(0, 0, 0, 90))
    return finish(im, size, size), (0.5, 0.95)


def _star(cx, cy, r, rot=0.0, inner=0.45):
    return [(cx + (r if i % 2 == 0 else r * inner) * math.cos(rot + i * math.pi / 5 - math.pi / 2),
             cy + (r if i % 2 == 0 else r * inner) * math.sin(rot + i * math.pi / 5 - math.pi / 2)) for i in range(10)]


def d_halo_stars(t, size=220, seed=8):
    """头顶光环：深色细椭圆 + 两颗黄星绕圈转（晕乎乎）。"""
    s = size * SS
    im = canvas(size, size); d = ImageDraw.Draw(im)
    k = pop(t)
    cx, cy, rx, ry = s / 2, s * 0.6, s * 0.38 * k, s * 0.11 * k
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=(40, 30, 20, 230), width=max(2, int(s * 0.012)))
    for j in range(2):
        a = t * 4.0 + j * math.pi
        x, y = cx + rx * math.cos(a), cy + ry * math.sin(a)
        d.polygon(_star(x, y, s * 0.07 * k, a), fill=YELLOW, outline=(40, 30, 20, 255))
    return finish(im, size, size), (0.5, 0.8)


def chalk(im, seed, edge=3):
    """粉笔质感：线芯保留，只在笔画边缘 edge 像素内随机挖掉颗粒、留断点（整条线均匀挖会像虚线）。"""
    a = np.array(im)
    al = a[..., 3].astype(np.float32) / 255
    core = cv2.erode((al > 0.5).astype(np.uint8), np.ones((2 * edge + 1, 2 * edge + 1), np.uint8)).astype(np.float32)
    rng = np.random.default_rng(seed)
    grain = cv2.GaussianBlur(rng.random(al.shape).astype(np.float32), (0, 0), 0.8)
    keep = np.maximum(core, (grain > 0.47).astype(np.float32))
    a[..., 3] = (al * keep * 255).astype(np.uint8)
    return Image.fromarray(a)


def _chalk_star(d, x, y, r, rot, width, rng):
    """一笔画的空心五角星：从一个尖开始连 5 条边，首尾略出头。"""
    pts = _star(x, y, r, rot)
    pts = jitter(pts + [pts[0], pts[1]], rng, width * 0.12)
    e0, e1 = pts[-2], pts[-1]
    pts[-1] = (e0[0] + 0.25 * (e1[0] - e0[0]), e0[1] + 0.25 * (e1[1] - e0[1]))          # 收笔只走四分之一，出头不闭合
    d.line(pts, fill=WHITE, width=width, joint='curve')
    for px, py in (pts[0], pts[-1]):
        d.ellipse([px - width / 2, py - width / 2, px + width / 2, py + width / 2], fill=WHITE)


def sparkle_star_layout(t, seed=9, rot=0.0):
    """d_sparkle_stars 每颗星在第 t 秒的 (相对锚点的 dx, dy, 半径)，按 1080 宽画面的像素；还没冒出来的星是 None。
    rot 把整圈星的方向一起转一个角度（弧度），调用方用它把星星炸开的方向转离人脸。"""
    rng0 = random.Random(seed)
    n, out = 6, []
    for j in range(n):
        born = 0.0 if j == 0 else 0.05 + 0.15 * (j - 1) / (n - 2)
        a = -math.pi / 2 + 2 * math.pi * j / n + rng0.uniform(-0.35, 0.35) + rot           # 方向均匀散开
        u = t - born
        grow = min(1.0, max(0.0, u) / 0.15)
        R = (12 + 83 * ease_out_back(grow)) * (1 + 0.35 * max(0.0, u - 0.2))          # 半径 12→95px（星宽约 190px）
        dist = 50 + 1400 * max(0.0, u - 0.06) ** 1.2 * rng0.uniform(0.75, 1.2)      # 0.6 秒时有的已飘出画面
        spin = rng0.uniform(0, 1) + 0.25 * max(0.0, u) * rng0.choice((-1, 1))
        out.append(None if u < 0 else (dist * math.cos(a), dist * math.sin(a), R, spin))
    return out


def d_sparkle_stars(t, size=1000, seed=9, rot=0.0, hide=()):
    """第一人称开场：手链处炸出粉笔星星（ODD 原片 0.10-0.63 秒）。画布中心是锚点（手），size 按 1080 宽画面算。
    0.00 冒出一颗小星；0.05-0.20 依次再冒 4-5 颗，由小长大到约 190px；之后边放大边向四周飘散，每颗轻微转，线条每 2 帧抖一次。
    rot 整圈转向（弧度），hide 是这一帧不画的星的序号（落在人脸上的）；每颗星的位置见 sparkle_star_layout。"""
    s = size * SS
    im = canvas(size, size); d = ImageDraw.Draw(im)
    rng = random.Random(seed_of(t, seed))
    width = int(15 * SS)
    for j, st in enumerate(sparkle_star_layout(t, seed, rot)):
        if st is None or j in hide: continue
        dx, dy, R, spin = st
        _chalk_star(d, s / 2 + dx * SS, s / 2 + dy * SS, R * SS, spin, width, rng)
    im = finish(im, size, size)
    return chalk(im, seed_of(t, seed), edge=2), (0.5, 0.5)


def d_heart_burst(t, size=420, seed=10):
    """地上的粉笔爱心（ODD 原片 2.83 秒）：实心米白填充带纸面纹理，外圈浅色描边和填充错位约 5px；
    周围 12-14 根放射短线，每 2-3 帧闪一下。第一帧就在，没有弹出。爱心宽约 200px（按 1080 宽画面）。"""
    s = size * SS
    im = canvas(size, size); d = ImageDraw.Draw(im)
    rng0 = random.Random(seed); rng = random.Random(seed_of(t, seed))
    cx, cy, r = s / 2, s * 0.52, 100 * SS
    def heart(dx=0.0, dy=0.0, rr=r):
        return [(cx + dx + rr * math.sin(u) ** 3, cy + dy - rr * (13 * math.cos(u) - 5 * math.cos(2 * u) - 2 * math.cos(3 * u) - math.cos(4 * u)) / 16)
                for u in np.linspace(0, 2 * math.pi, 60)]
    d.polygon(jitter(heart(), rng, 1.5 * SS), fill=(232, 230, 224, 255))
    stroke(d, jitter(heart(5 * SS, -4 * SS, r * 1.04), rng, 1.5 * SS), (245, 243, 238, 255), int(5.5 * SS))
    phase = int(t * FPS) // 2
    for j in range(13):
        a = 2 * math.pi * j / 13 + rng0.uniform(-0.15, 0.15)
        if random.Random(seed * 100 + j * 7 + phase).random() < 0.3: continue           # 每 2 帧有几根暗下去，像在闪
        r0 = r * rng0.uniform(1.15, 1.3); L = rng0.uniform(12, 20) * SS
        p0 = (cx + r0 * math.cos(a), cy - r * 0.1 + r0 * math.sin(a)); p1 = (p0[0] + L * math.cos(a), p0[1] + L * math.sin(a))
        stroke(d, [p0, p1], WHITE, int(4 * SS))
    im = finish(im, size, size)
    a = np.array(im)
    tex = cv2.GaussianBlur(np.random.default_rng(seed).random(a.shape[:2]).astype(np.float32), (0, 0), 1.2)
    a[..., :3] = np.clip(a[..., :3].astype(np.float32) * (0.9 + 0.2 * tex[..., None]), 0, 255).astype(np.uint8)   # 纸面纹理
    return chalk(Image.fromarray(a), seed_of(t, seed), edge=2), (0.5, 0.52)


def d_cartoon_eyes(t, size=240, seed=11, dur=0.8):
    """一对卡通大眼睛（白眼球黑瞳孔粗眉），中间眨一次眼。"""
    s = size * SS
    im = canvas(size, size); d = ImageDraw.Draw(im)
    k = pop(t)
    blink = abs(t - dur * 0.45) < 0.06
    for fx in (0.3, 0.7):
        cx, cy, rx, ry = s * fx, s * 0.55, s * 0.15 * k, s * 0.19 * k
        if blink:
            d.arc([cx - rx, cy - ry * 0.4, cx + rx, cy + ry * 0.4], 0, 180, fill=INK, width=int(s * 0.025))
        else:
            d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=WHITE, outline=INK, width=int(s * 0.02))
            pr = rx * 0.45
            d.ellipse([cx - pr + rx * 0.15, cy - pr + ry * 0.15, cx + pr + rx * 0.15, cy + pr + ry * 0.15], fill=INK)
        d.line([(cx - rx, cy - ry * 1.35), (cx + rx, cy - ry * 1.2)], fill=(120, 50, 30, 255), width=int(s * 0.04))
    return finish(im, size, size), (0.5, 0.55)


def d_sweat(t, size=160, seed=12):
    """一串浅蓝色卡通汗滴。"""
    s = size * SS
    im = canvas(size, size); d = ImageDraw.Draw(im)
    k = pop(t)
    for j, (fx, fy, fr) in enumerate(((0.3, 0.35, 0.12), (0.62, 0.55, 0.09), (0.82, 0.78, 0.07))):
        if t < j * 0.08: continue
        cx, cy, r = s * fx, s * fy + s * 0.05 * math.sin(t * 6 + j), s * fr * k
        pts = [(cx, cy - r * 1.8)] + [(cx + r * math.cos(u), cy + r * math.sin(u)) for u in np.linspace(-0.2, math.pi + 0.2, 16)]
        d.polygon(pts, fill=(150, 210, 255, 255), outline=(40, 90, 160, 255))
    return finish(im, size, size), (0.2, 0.9)


def d_handwrite_word(t, size=260, seed=13, text='花', color=(170, 90, 220, 255)):
    """粗笔手写一个字，从左往右写出来（颜色跟被标注的物体一致）。"""
    lay = _text_layer(text, font('hand', int(size * 0.7)), color, 0, None)
    reveal = min(1.0, t / 0.4)
    a = np.array(lay)
    cut = int(a.shape[1] * reveal)
    a[:, cut:, 3] = 0
    lay = Image.fromarray(a).rotate(-6, expand=True, resample=Image.BICUBIC)
    im = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    im.alpha_composite(lay, ((size - lay.width) // 2, (size - lay.height) // 2))
    return im, (0.5, 0.5)


def mask_contour(mask_l, w, h, grow=10):
    """把主体蒙版（L 模式，白=主体）缩放到画布大小，外扩 grow 像素后取最大外轮廓，返回平滑后的点列。"""
    import cv2
    m = np.array(mask_l.convert('L').resize((w, h))) > 127
    m = cv2.dilate(m.astype(np.uint8) * 255, np.ones((grow * 2 + 1, grow * 2 + 1), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs: return None
    c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    k = 9                                             # 滑动平均去锯齿
    pad = np.concatenate([c[-k:], c, c[:k]])
    sm = np.stack([np.convolve(pad[:, j], np.ones(2 * k + 1) / (2 * k + 1), 'valid') for j in range(2)], 1)
    return sm[::3]


def dashed_outline(contour, t, w, h, dx=0.0, dy=0.0, seed=14, width=6, dash=26, gap=16):
    """沿主体轮廓画白色虚线描边：0.3 秒内一圈画出来，之后每 3 帧换一次抖动。"""
    im = Image.new('RGBA', (w * SS, h * SS), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    rng = random.Random(seed_of(t, seed))
    pts = [((x + dx) * SS + rng.gauss(0, 1.2 * SS), (y + dy) * SS + rng.gauss(0, 1.2 * SS)) for x, y in contour]
    seg = np.hypot(*np.diff(np.array(pts + pts[:1]), axis=0).T)
    total = seg.sum(); show = total * min(1.0, t / 0.3)
    run, on, acc = 0.0, True, 0.0
    cur = [pts[0]]
    for i in range(len(pts)):
        p1 = pts[(i + 1) % len(pts)]
        acc += seg[i]; run += seg[i]
        if acc > show: break
        cur.append(p1)
        if run >= (dash if on else gap) * SS:
            if on and len(cur) > 1: d.line(cur, fill=(0, 0, 0, 70), width=(width + 4) * SS, joint='curve'); d.line(cur, fill=WHITE, width=width * SS, joint='curve')
            on = not on; run = 0.0; cur = [p1]
    if on and len(cur) > 1: d.line(cur, fill=WHITE, width=width * SS, joint='curve')
    return im.resize((w, h), Image.LANCZOS)


def cutout_sticker(frame_rgb, mask_l, border=12):
    """从画面里抠出主体，加白边和阴影，做成贴纸。返回 (贴纸 RGBA, 贴纸中心在原画面里的坐标)。"""
    import cv2
    h, w = frame_rgb.shape[:2]
    m = (np.array(mask_l.convert('L').resize((w, h))) > 127).astype(np.uint8) * 255
    ys, xs = np.nonzero(m)
    if len(xs) == 0: return None, None
    x0, x1, y0, y1 = max(0, xs.min() - border * 2), min(w, xs.max() + border * 2), max(0, ys.min() - border * 2), min(h, ys.max() + border * 2)
    sub = m[y0:y1, x0:x1]
    outer = cv2.dilate(sub, np.ones((border * 2 + 1, border * 2 + 1), np.uint8))
    rgba = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
    rgba[..., :3] = 255; rgba[..., 3] = outer
    inner = sub > 0
    rgba[inner, :3] = frame_rgb[y0:y1, x0:x1][inner]
    st = Image.fromarray(rgba)
    sh = Image.new('RGBA', (st.width + 40, st.height + 40), (0, 0, 0, 0))
    shadow = Image.new('RGBA', st.size, (0, 0, 0, 120)); shadow.putalpha(st.getchannel('A').point(lambda v: 120 if v > 0 else 0))
    sh.alpha_composite(shadow, (24, 28)); sh = sh.filter(ImageFilter.GaussianBlur(8)); sh.alpha_composite(st, (20, 20))
    return sh, ((x0 + x1) / 2 + 4, (y0 + y1) / 2 + 4)


def sticker_pop(sticker, t, fly=0.22):
    """白边贴纸从镜头方向飞入落位：1.6 倍缩到 1 倍，带一点旋转回正。"""
    k = min(1.0, t / fly)
    e = 1 - (1 - k) ** 3
    sc = 1.6 - 0.6 * e
    ang = 8 * (1 - e)
    im = sticker.rotate(ang, expand=True, resample=Image.BICUBIC)
    return im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.LANCZOS)


def _twinkle_star(d, cx, cy, r, fill, rot=0.0):
    """四角闪光星（中间收腰的十字星）。"""
    pts = []
    for i in range(8):
        a = rot + i * math.pi / 4
        rr = r if i % 2 == 0 else r * 0.22
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    d.polygon(pts, fill=fill)


def d_sparkles(t, size=260, seed=15, color=WHITE):
    """3-5 颗四角闪光星围着主体错开闪烁（亮 → 缩小 → 再亮），带一点柔光。"""
    s = size * SS
    im = canvas(size, size); d = ImageDraw.Draw(im)
    rng0 = random.Random(seed)
    n = rng0.randint(3, 5)
    for j in range(n):
        a = rng0.uniform(0, 2 * math.pi); dist = rng0.uniform(0.18, 0.42) * s
        x, y = s / 2 + dist * math.cos(a), s / 2 + dist * math.sin(a)
        ph = rng0.uniform(0, 1)
        tw = 0.55 + 0.45 * math.cos(2 * math.pi * (t * 2.2 + ph))
        r = s * rng0.uniform(0.05, 0.09) * tw * pop(t - j * 0.05, 0.2)
        if r > 1: _twinkle_star(d, x, y, r, color)
    im = finish(im, size, size)
    glow = im.filter(ImageFilter.GaussianBlur(4))
    out = Image.new('RGBA', im.size, (0, 0, 0, 0)); out.alpha_composite(glow); out.alpha_composite(im)
    return out, (0.5, 0.5)


def _cloud_pts(cx, cy, w, rng):
    """一朵线描小云：底边一条线 + 上面三个鼓包。"""
    pts = []
    bumps = [(-0.32, 0.22), (0.0, 0.34), (0.3, 0.24)]
    pts.append((cx - w * 0.5, cy))
    for bx, br in bumps:
        for u in np.linspace(math.pi, 2 * math.pi, 10):
            pts.append((cx + bx * w + br * w * 0.5 * math.cos(u), cy - 0.02 * w + br * w * 0.55 * math.sin(u) * 0.9))
    pts.append((cx + w * 0.5, cy)); pts.append((cx - w * 0.5, cy))
    return jitter(pts, rng, w * 0.006)


def d_clouds(t, size=420, seed=16):
    """天空里两朵线描小云，左右慢慢飘。"""
    s = size * SS
    im = canvas(size, int(size * 0.5)); d = ImageDraw.Draw(im)
    rng = random.Random(seed_of(t, seed)); k = pop(t, 0.25)
    for j, (fx, fy, fw) in enumerate(((0.28, 0.55, 0.36), (0.72, 0.32, 0.26))):
        cx = s * fx + s * 0.03 * math.sin(t * 1.5 + j * 2)
        pts = _cloud_pts(cx, s * 0.5 * fy, s * fw * k, rng)
        if k > 0.05: stroke(d, pts, WHITE, max(2, int(s * 0.008)), outline=(0, 0, 0, 60), ow=max(1, int(s * 0.003)))
    return finish(im, size, int(size * 0.5)), (0.5, 0.5)


def d_sun_rays(t, size=300, seed=17):
    """手绘太阳：一圈抖动的圆 + 一圈慢慢转的光芒短线，套在画面里的太阳上。"""
    s = size * SS
    im = canvas(size, size); d = ImageDraw.Draw(im)
    rng = random.Random(seed_of(t, seed)); k = pop(t, 0.22)
    cx = cy = s / 2; r = s * 0.17 * k
    if r < 2: return finish(im, size, size), (0.5, 0.5)
    circ = jitter([(cx + r * math.cos(u), cy + r * math.sin(u)) for u in np.linspace(0, 2 * math.pi, 36)], rng, s * 0.004)
    stroke(d, circ, (255, 236, 160, 255), max(2, int(s * 0.012)))
    for i in range(10):
        a = i * 2 * math.pi / 10 + t * 0.8
        r0, r1 = r * 1.35, r * (1.75 + 0.12 * math.sin(t * 6 + i))
        stroke(d, jitter([(cx + r0 * math.cos(a), cy + r0 * math.sin(a)), (cx + r1 * math.cos(a), cy + r1 * math.sin(a))], rng, s * 0.003),
               (255, 236, 160, 255), max(2, int(s * 0.012)))
    return finish(im, size, size), (0.5, 0.5)


KAOMOJI = ['happy', 'wink', 'shy', 'wow', 'smug']


def d_kaomoji(t, size=200, seed=18, mood=None):
    """在杯子、食物、水果这类圆东西上画一张小脸：眼睛 + 嘴 + 腮红，偶尔眨眼。"""
    s = size * SS
    im = canvas(size, size); d = ImageDraw.Draw(im)
    mood = mood or KAOMOJI[seed % len(KAOMOJI)]
    k = pop(t, 0.2); w = max(2, int(s * 0.03 * k))
    if k < 0.05: return finish(im, size, size), (0.5, 0.5)
    ex, ey, er = s * 0.2 * k, s * 0.42, s * 0.07 * k
    blink = (int(t * FPS) % 45) < 3
    for side in (-1, 1):
        x = s / 2 + side * ex
        if mood in ('happy', 'shy') or blink or (mood == 'wink' and side == 1):
            d.arc([x - er, ey - er, x + er, ey + er], 200, 340, fill=INK, width=w)
        elif mood == 'wow':
            d.ellipse([x - er * 0.6, ey - er, x + er * 0.6, ey + er], fill=INK)
        elif mood == 'smug':
            d.line([(x - er, ey), (x + er, ey)], fill=INK, width=w)
        else:
            d.ellipse([x - er * 0.55, ey - er * 0.55, x + er * 0.55, ey + er * 0.55], fill=INK)
        d.ellipse([x - er * 1.1, ey + er * 1.3, x + er * 1.1, ey + er * 2.0], fill=(255, 130, 150, 150))
    my = s * 0.6
    if mood == 'wow':
        d.ellipse([s / 2 - er * 0.6, my - er * 0.4, s / 2 + er * 0.6, my + er * 0.9], outline=INK, width=w)
    else:
        d.arc([s / 2 - er * 1.2, my - er * 1.0, s / 2 + er * 1.2, my + er * 0.6], 20, 160, fill=INK, width=w)
    im = finish(im, size, size)
    # 白色描边：小脸画在深色杯子、食物上也看得清
    a = np.array(im); alpha = Image.fromarray(a[..., 3]).filter(ImageFilter.MaxFilter(5))
    halo = Image.new('RGBA', im.size, (255, 255, 255, 0)); halo.putalpha(alpha.point(lambda v: 230 if v > 40 else 0))
    halo.alpha_composite(im)
    return halo, (0.5, 0.5)


def d_hearts(t, size=240, seed=19):
    """两三颗小爱心从主体头顶往上飘、慢慢变淡。"""
    s = size * SS
    im = canvas(size, size); d = ImageDraw.Draw(im)
    for j in range(3):
        tj = t - j * 0.18
        if tj <= 0: continue
        rise = min(1.0, tj / 0.9)
        cx = s * (0.35 + 0.15 * j) + s * 0.05 * math.sin(tj * 5 + j)
        cy = s * (0.85 - 0.55 * rise)
        r = s * 0.075 * pop(tj, 0.15)
        a = int(255 * (1 - max(0, rise - 0.6) / 0.4))
        pts = [(cx + r * 16 * math.sin(u) ** 3 / 16, cy - r * (13 * math.cos(u) - 5 * math.cos(2 * u) - 2 * math.cos(3 * u) - math.cos(4 * u)) / 16)
               for u in np.linspace(0, 2 * math.pi, 30)]
        d.polygon(pts, fill=(255, 92, 120, a), outline=(255, 255, 255, a))
    return finish(im, size, size), (0.5, 0.92)


def d_speech(t, size=260, seed=20, text='喵~', color=WHITE):
    """手写小字（拟声词/一句话），带两根小强调线，轻轻晃。"""
    k = pop(t, 0.2)
    lay = _text_layer(text, font('hand', int(size * 0.32)), color, max(2, int(size * 0.02)), (30, 30, 30, 230))
    lay = lay.rotate(-8 + 3 * math.sin(t * 5), expand=True, resample=Image.BICUBIC)
    sc = max(0.05, k)
    lay = lay.resize((max(1, int(lay.width * sc)), max(1, int(lay.height * sc))), Image.LANCZOS)
    im = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    im.alpha_composite(lay, ((size - lay.width) // 2, (size - lay.height) // 2))
    d = ImageDraw.Draw(im)
    if k > 0.6:
        x0, y0 = (size + lay.width) // 2, (size - lay.height) // 2
        for a in (-60, -25):
            ar = math.radians(a)
            d.line([(x0 + 4, y0 + 6), (x0 + 4 + size * 0.09 * math.cos(ar), y0 + 6 + size * 0.09 * math.sin(ar))], fill=color, width=max(2, size // 70))
    return im, (0.5, 0.5)


def d_speed_lines(t, size=300, seed=21, direction=-1):
    """3-4 根白色速度线拖在运动主体后面（direction=-1 表示主体往右走、线在左边）。"""
    s = size * SS
    im = canvas(size, int(size * 0.6)); d = ImageDraw.Draw(im)
    rng = random.Random(seed_of(t, seed)); k = pop(t, 0.15)
    for j in range(4):
        y = s * 0.6 * (0.2 + 0.2 * j) + rng.gauss(0, s * 0.004)
        L = s * (0.22 + 0.1 * ((j + 1) % 2)) * k
        x1 = s * 0.5 + direction * s * 0.05; x0 = x1 + direction * L
        stroke(d, [(x0, y), (x1, y)], WHITE, max(2, int(s * 0.01)), outline=(0, 0, 0, 60), ow=1)
    return finish(im, size, int(size * 0.6)), (0.5, 0.5)


DOODLES = dict(burst_lines=d_burst_lines, white_ticks=d_white_ticks, surprise_lines=d_surprise_lines,
               question=d_question, qqq=d_qqq, anger=d_anger, scribble=d_scribble, halo_stars=d_halo_stars,
               sparkle_stars=d_sparkle_stars, heart_burst=d_heart_burst, cartoon_eyes=d_cartoon_eyes, sweat=d_sweat,
               handwrite_word=d_handwrite_word, sparkles=d_sparkles, clouds=d_clouds, sun_rays=d_sun_rays,
               kaomoji=d_kaomoji, hearts=d_hearts, speech=d_speech, speed_lines=d_speed_lines)
# 这些贴纸本身已经有自己的动画（转圈、飘、闪），不再额外摇摆
NO_WOBBLE = {'clouds', 'sun_rays', 'hearts', 'speed_lines', 'halo_stars', 'sparkles', 'sparkle_stars', 'cartoon_eyes', 'kaomoji', 'heart_burst'}


def doodle(kind, t, scale=1.0, wobble=True, **kw):
    """取某种贴纸在出现后第 t 秒的样子。统一加「活」的感觉：轻微左右摇摆（约 ±4°，每秒 1.5 次）+ 呼吸缩放（±3%）。"""
    fn = DOODLES[kind]
    im, anc = fn(t, **kw)
    if wobble and kind not in NO_WOBBLE and t > 0.15:
        ang = 4 * math.sin(2 * math.pi * 1.5 * t)
        breath = 1 + 0.03 * math.sin(2 * math.pi * 1.1 * t)
        w0, h0 = im.size
        ax, ay = anc[0] * w0, anc[1] * h0
        big = Image.new('RGBA', (w0 * 2, h0 * 2), (0, 0, 0, 0)); big.alpha_composite(im, (int(w0 - ax), int(h0 - ay)))
        big = big.rotate(ang, center=(w0, h0), resample=Image.BICUBIC)
        im = big.crop((int(w0 - ax), int(h0 - ay), int(w0 - ax) + w0, int(h0 - ay) + h0))
        scale *= breath
    if scale != 1.0:
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.LANCZOS)
    return im, anc


# ------------------------------------------------------------------ 开场钩子与文字

def title_3d(text, t, width_px=640, angle=-6, color=(255, 210, 30), reveal=0.6, shear=0.18, rtl=False, outline=0, depth=14):
    """3D 黄色粗斜体片名：带厚度挤出 + 斜切透视 + 擦出（ODD Moment 的样子）。
    rtl=True 从右往左逐个字母长出（接力开场）；outline 是深棕描边的像素宽（按 200 号字），depth 是挤出厚度。"""
    fnt = font('latin', 200)
    face = _text_layer(text, fnt, color + (255,), outline, (70, 40, 12, 255) if outline else None)
    lay = Image.new('RGBA', (face.width + depth + 4, face.height + depth + 4), (0, 0, 0, 0))
    side = Image.new('RGBA', face.size, (190, 110, 0, 255))
    side.putalpha(face.getchannel('A'))
    for i in range(depth, 0, -1):
        lay.alpha_composite(side, (i, i))
    lay.alpha_composite(face, (0, 0))
    a = np.array(lay); a[..., 3] = (a[..., 3] * 0.97).astype(np.uint8)
    lay = Image.fromarray(a)
    # 斜切（模拟沿地面方向的透视）+ 旋转
    w0, h0 = lay.size
    lay = lay.transform((int(w0 + h0 * shear), h0), Image.AFFINE, (1, shear, -h0 * shear, 0, 1, 0), resample=Image.BICUBIC)
    lay = lay.rotate(angle, expand=True, resample=Image.BICUBIC)
    sc = width_px / lay.width
    lay = lay.resize((int(lay.width * sc), int(lay.height * sc)), Image.LANCZOS)
    p = min(1.0, max(0.0, t / reveal))
    a = np.array(lay)
    cut = int(a.shape[1] * (1 - (1 - p) ** 2))
    if rtl: a[:, :a.shape[1] - cut, 3] = 0
    else: a[:, cut:, 3] = 0
    return Image.fromarray(a)


def kraft_card(lines, width_px=330, seed=21):
    """牛皮纸手写便签：左侧打孔透底、纸张纹理、轻阴影。返回 RGBA。"""
    w, h = width_px, int(width_px * 1.05)
    rng = np.random.default_rng(seed)
    base = np.zeros((h, w, 4), np.uint8)
    tex = rng.normal(0, 7, (h // 4 + 1, w // 4 + 1))
    tex = np.kron(tex, np.ones((4, 4)))[:h, :w]
    base[..., 0] = np.clip(205 + tex, 0, 255); base[..., 1] = np.clip(168 + tex, 0, 255); base[..., 2] = np.clip(110 + tex * 0.8, 0, 255)
    base[..., 3] = 255
    im = Image.fromarray(base)
    d = ImageDraw.Draw(im)
    for j in range(4):                      # 打孔：挖成透明
        cy = int(h * (0.18 + j * 0.21)); r = int(w * 0.03)
        d.ellipse([w * 0.06 - r, cy - r, w * 0.06 + r, cy + r], fill=(0, 0, 0, 0))
    fnt = font('hand', int(w * 0.12))
    y = h * 0.16
    for i, ln in enumerate(lines):
        x = w * (0.2 if i < len(lines) - 1 else 0.52)
        d.text((x, y), ln, font=fnt, fill=(35, 30, 25, 240))
        y += w * 0.18 if i < len(lines) - 2 else w * 0.26
    im = im.rotate(-1.5, expand=True, resample=Image.BICUBIC)
    shadow = Image.new('RGBA', (im.width + 30, im.height + 30), (0, 0, 0, 0))
    sh = Image.new('RGBA', im.size, (0, 0, 0, 110)); sh.putalpha(im.getchannel('A').point(lambda v: 110 if v > 0 else 0))
    shadow.alpha_composite(sh, (14, 18))
    shadow = shadow.filter(ImageFilter.GaussianBlur(9))
    shadow.alpha_composite(im, (6, 6))
    return shadow


def title_stack(lines, t, width_px=1080, margin=60, row_h=200, stagger=0.1, rise=0.1):
    """城市碎片片名（ODD 1.28 秒）：超粗窄长无衬线大写，左对齐（左边距 margin），每行字高 row_h（按 1080 宽画面约 14% 画高），
    字身上半是由细到粗的水平条纹、下半实心，无描边无阴影；逐行从本行底线往上升出（rise 秒），两行错开 stagger 秒，不缩放不回弹。"""
    fnt = font('condensed', int(row_h * 1.32))
    rows = []
    for ln in lines:
        lay = _text_layer(ln.upper(), fnt, WHITE, 0, None)
        bb = lay.getbbox() or (0, 0, lay.width, lay.height)
        lay = lay.crop(bb)
        a = np.array(lay); hh = a.shape[0]
        y = 0; gap = 3.0; bar = 2.0                                    # 上半截条纹：顶端 2px 条 3px 缝，往下条越来越粗、缝越来越窄
        mask = np.ones(hh, np.float32)
        while y < hh * 0.5:
            g0 = int(y + bar); g1 = int(g0 + gap)
            mask[g0:min(g1, hh)] = 0
            y = g1; bar *= 1.35; gap = max(0.8, gap * 0.85)
        a[..., 3] = (a[..., 3] * mask[:, None]).astype(np.uint8)
        rows.append(Image.fromarray(a))
    scale = row_h / max(r.height for r in rows)
    rows = [r.resize((max(1, int(r.width * scale)), int(row_h))) for r in rows]
    gapy = int(row_h * 0.12)
    out = Image.new('RGBA', (width_px, (row_h + gapy) * len(rows)), (0, 0, 0, 0))
    for i, r in enumerate(rows):
        u = min(1.0, max(0.0, (t - i * stagger) / rise))
        if u <= 0: continue
        vis = int(row_h * (1 - (1 - u) ** 2))                          # 从本行底线往上露出
        y0 = i * (row_h + gapy)
        piece = r.crop((0, 0, r.width, max(1, vis)))
        out.alpha_composite(piece, (margin, y0 + row_h - vis))
    return out


def serif_title(text, t, width_px=760, fade=0.2):
    """花田错墙前大字：白色衬线小型大写，字距开，淡入；和环绕署名、水印同一套字。"""
    lay = _text_layer(' '.join(text.upper()), font('serif_caps', 120), (250, 250, 250, 255), 0, None)
    sc = width_px / lay.width
    lay = lay.resize((max(1, int(lay.width * sc)), max(1, int(lay.height * sc))), Image.LANCZOS)
    a = np.array(lay); a[..., 3] = (a[..., 3] * min(1.0, max(0.0, t / fade))).astype(np.uint8)
    return Image.fromarray(a)


def ring_text(text, t, rx=300, ry=80, speed=1.6):
    """3D 环绕文字：字沿椭圆排布并旋转，后半圈变小变暗（模拟绕到物体后面）。返回 (后半圈层, 前半圈层)。"""
    fnt = font('serif_caps', 100)                     # 花田错：白色衬线小型大写
    chars = list(text)
    n = len(chars)
    back = Image.new('RGBA', (int(rx * 2.4), int(ry * 2 + 160)), (0, 0, 0, 0))
    front = back.copy()
    cx, cy = back.width / 2, back.height / 2
    for i, ch in enumerate(chars):
        a = 2 * math.pi * i / n + t * speed
        x, y = cx + rx * math.sin(a), cy + ry * math.cos(a)
        depth = math.cos(a)                           # >0 在前
        g = _text_layer(ch, fnt, (255, 255, 255, 255), 0, None)
        sc = 0.75 + 0.35 * (depth + 1) / 2
        sx = max(0.15, abs(math.cos(a)) ** 0.5) * sc
        g = g.resize((max(1, int(g.width * sx)), max(1, int(g.height * sc))), Image.LANCZOS)
        if depth < 0:
            arr = np.array(g); arr[..., 3] = (arr[..., 3] * 0.55).astype(np.uint8); g = Image.fromarray(arr)
        (front if depth >= 0 else back).alpha_composite(g, (int(x - g.width / 2), int(y - g.height / 2)))
    return back, front


def city_text(text, t, width_px=600, slide=0.25):
    """城市名（花田错 0.13 秒）：明黄粗斜体大写，带轻微投影，slide 秒内从左往右滑入（ease-out，字从左边逐渐露出）。"""
    lay = _text_layer(text.upper(), font('latin', 220), (255, 214, 40, 255), 0, None)
    sh = Image.new('RGBA', (lay.width + 16, lay.height + 16), (0, 0, 0, 0))
    a = lay.getchannel('A').point(lambda v: int(v * 0.35))
    dark = Image.new('RGBA', lay.size, (40, 30, 0, 0)); dark.putalpha(a)
    sh.alpha_composite(dark, (8, 10)); sh = sh.filter(ImageFilter.GaussianBlur(4)); sh.alpha_composite(lay, (0, 0))
    sc = width_px / sh.width
    sh = sh.resize((max(1, int(sh.width * sc)), max(1, int(sh.height * sc))), Image.LANCZOS)
    u = 1 - (1 - min(1.0, max(0.0, t / slide))) ** 3
    out = Image.new('RGBA', sh.size, (0, 0, 0, 0))
    out.paste(sh, (int(-(1 - u) * 0.6 * sh.width), 0))             # 整行从左边滑进来，左边缘外的部分先看不见
    a = np.array(out); a[..., 3] = (a[..., 3] * min(1.0, 0.3 + u)).astype(np.uint8)
    return Image.fromarray(a)


def now_playing(song, artist, t, cover=None, width_px=640):
    """iOS「正在播放」胶囊条（冬日歌词 0.60 秒）：纯黑不透明细长条（高:宽约 1:8.5），左边方形封面、歌名常规字重、歌手名更小，右边暂停/下一首。
    没给封面时画一张印歌名的方形封面（不裁画面）。入场位置和转角由渲染按时间算。"""
    w, h = width_px, int(width_px * 0.118)
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=h // 2, fill=(12, 12, 14, 255))
    pad = int(h * 0.16); cs = h - pad * 2
    cx0 = pad + h // 6
    if cover is not None:
        c = cover.convert('RGBA').resize((cs, cs), Image.LANCZOS)
    else:
        c = Image.new('RGBA', (cs, cs), (58, 66, 84, 255)); dc = ImageDraw.Draw(c)
        word = song.split(' ')[0][:2]
        dc.text((cs / 2, cs / 2), word, font=font('bold', int(cs * 0.42)), fill=(235, 235, 240, 255), anchor='mm')
    m = Image.new('L', (cs, cs), 0); ImageDraw.Draw(m).rounded_rectangle([0, 0, cs - 1, cs - 1], radius=cs // 5, fill=255)
    im.paste(c, (cx0, pad), m)
    tx = cx0 + cs + int(h * 0.22)
    d.text((tx, h * 0.16), song, font=font('regular', int(h * 0.30)), fill=(255, 255, 255, 255))
    d.text((tx, h * 0.55), artist, font=font('regular', int(h * 0.22)), fill=(160, 160, 166, 255))
    bx = w - h * 1.25; by = h / 2
    bw = h * 0.07
    d.rectangle([bx - bw * 2, by - h * 0.17, bx - bw, by + h * 0.17], fill=WHITE)
    d.rectangle([bx + bw, by - h * 0.17, bx + bw * 2, by + h * 0.17], fill=WHITE)
    nx = w - h * 0.62
    d.polygon([(nx - h * 0.12, by - h * 0.15), (nx + h * 0.04, by), (nx - h * 0.12, by + h * 0.15)], fill=WHITE)
    d.polygon([(nx + h * 0.02, by - h * 0.15), (nx + h * 0.18, by), (nx + h * 0.02, by + h * 0.15)], fill=WHITE)
    return im


def lyric(text, t, kind, width_px=None):
    """场景里的歌词字：屏幕发光字 / 小白字 / 一句吐槽 / 逐字散开 / 结尾闪烁。"""
    if kind == 'lyric_screen':
        n = len(text); shown = text[:max(1, min(n, int(t / 0.05) + 1))]
        lay = _text_layer(shown, font('bold', 84), (255, 250, 235, 255), 0, None)
        glow = lay.filter(ImageFilter.GaussianBlur(8))
        out = Image.new('RGBA', lay.size, (0, 0, 0, 0)); out.alpha_composite(glow); out.alpha_composite(lay)
        return out
    if kind in ('lyric_small', 'lyric_small_flicker'):
        lay = _text_layer(text, font('bold', 64), WHITE, 3, (0, 0, 0, 140))
        if kind == 'lyric_small_flicker' and t > 0.4 and int(t * FPS) % 2:
            return Image.new('RGBA', lay.size, (0, 0, 0, 0))
        return lay
    if kind == 'caption':
        return _text_layer(text, font('bold', 68), WHITE, 3, (0, 0, 0, 160)).rotate(-8, expand=True, resample=Image.BICUBIC)
    raise ValueError(kind)


def _soft_char(ch, size):
    """原片歌词字：白色无描边，带一层偏移 (1,2)px、模糊 2px、约 30% 不透明的软阴影。"""
    g = _text_layer(ch, font('bold', size), WHITE, 0, None)
    out = Image.new('RGBA', (g.width + 8, g.height + 8), (0, 0, 0, 0))
    sh = Image.new('RGBA', g.size, (0, 0, 0, 0)); sh.putalpha(g.getchannel('A').point(lambda v: int(v * 0.32)))
    out.alpha_composite(sh, (4 + 1, 4 + 2)); out = out.filter(ImageFilter.GaussianBlur(2)); out.alpha_composite(g, (4, 4))
    return out


def scatter_chars(text, t, ons=None, size=132, small=0.55, radius=130):
    """逐字散开（冬日歌词 10.35 秒）：第一个字大字落在中心（约 9% 画高），后面的字小一半，依次出现在中心的上、右、下、左，
    半径约 0.12 画宽；字直接出现，不弹。ons 是每个字相对出现的秒数（默认按原片 0 / 0.85 / 1.3 / 1.45）。
    返回 [(图, dx, dy)]，dx/dy 是相对中心的像素偏移。"""
    ons = ons or [0.0, 0.85, 1.3, 1.45, 1.6, 1.75][:len(text)]
    dirs = [(0, 0), (0, -1), (1, 0), (0, 1), (-1, 0), (0.7, -0.7)]
    out = []
    for i, ch in enumerate(text):
        if t < ons[min(i, len(ons) - 1)]: continue
        g = _soft_char(ch, size if i == 0 else int(size * small))
        dx, dy = dirs[i % len(dirs)]
        r = 0 if i == 0 else radius + (size * 0.25 if dy == 0 else 0)
        out.append((g, dx * r, dy * r))
    return out


def _dot(d, color):
    """水印中间的小圆点（字体里不一定有「·」这个字形，直接画）。"""
    im = Image.new('RGBA', (d, d), (0, 0, 0, 0))
    ImageDraw.Draw(im).ellipse([d * 0.3, d * 0.3, d * 0.7, d * 0.7], fill=color)
    return im


def watermark(text, style):
    if style == 'tiny_italic':        # ODD 便签/接力：细斜体，浅灰半透明
        return _text_layer(text, font('latin_thin', 34), (235, 235, 235, 150), 0, None)
    if style == 'spaced_caps':        # 花田错：白色衬线小型大写，字距开
        return _text_layer(' '.join(text.upper()), font('serif_caps', 26), (245, 245, 245, 235), 0, None)
    if style == 'geo_lower':          # ODD 第二批：小写几何无衬线，白色 90% 不透明
        f = ImageFont.truetype(find_font('Futura.ttc', 'Montserrat-SemiBold.ttf', 'Montserrat*', 'DejaVuSans.ttf'), 34)
        return _text_layer(text.lower(), f, (255, 255, 255, 230), 0, None)
    if style == 'hand_caps':          # 苏州河：手写大写，右倾约 12°，笔画约 3px
        f = ImageFont.truetype(find_font('Bradley Hand Bold.ttf', 'Noteworthy.ttc', 'LXGWWenKai*', 'DejaVuSans.ttf'), 46)
        lay = _text_layer(text.upper(), f, (255, 255, 255, 240), 1, (255, 255, 255, 240))
        return lay.transform((lay.width + int(lay.height * 0.22), lay.height), Image.AFFINE, (1, 0.21, -int(lay.height * 0.21), 0, 1, 0), Image.BICUBIC)
    if style == 'round_lower':        # 富士山下：白色几何圆体小写，纯白、无投影
        f = ImageFont.truetype(find_font('Arial Rounded Bold.ttf', 'Quicksand*', 'Nunito*', 'DejaVuSans-Bold.ttf'), 44)
        return _text_layer(text.lower(), f, (255, 255, 255, 255), 0, None)
    if style == 'hand_round':         # 甜啦啦：圆头手写粗体，外加约 2px 深色柔光，亮背景上也看得清
        f = ImageFont.truetype(find_font('ChalkboardSE.ttc', 'MarkerFelt.ttc', 'Caveat*', 'DejaVuSans-Bold.ttf'), 48, index=2) \
            if find_font('ChalkboardSE.ttc', 'MarkerFelt.ttc', 'Caveat*', 'DejaVuSans-Bold.ttf').endswith('ChalkboardSE.ttc') else \
            ImageFont.truetype(find_font('MarkerFelt.ttc', 'Caveat*', 'DejaVuSans-Bold.ttf'), 48)
        lay = _text_layer(text[:1].upper() + text[1:].lower(), f, (255, 255, 255, 255), 0, None)
        pad = 8; out = Image.new('RGBA', (lay.width + 2 * pad, lay.height + 2 * pad), (0, 0, 0, 0))
        g = Image.new('RGBA', out.size, (30, 20, 20, 0)); g.putalpha(Image.new('L', out.size, 0))
        a = Image.new('L', out.size, 0); a.paste(lay.getchannel('A'), (pad, pad))
        g.putalpha(a.filter(ImageFilter.GaussianBlur(3)).point(lambda v: int(v * 0.6)))
        out.alpha_composite(g); out.alpha_composite(lay, (pad, pad))
        return out
    if style == 'stack_glow':         # 冬日歌词：三行居中（小 edited、小符号、稍大名字小写），白色带柔光晕
        f1 = ImageFont.truetype(find_font('Arial Rounded Bold.ttf', 'Quicksand*', 'DejaVuSans.ttf'), 20)
        f2 = ImageFont.truetype(find_font('Arial Rounded Bold.ttf', 'Quicksand*', 'DejaVuSans-Bold.ttf'), 40)
        rows = [_text_layer('edited', f1, (255, 255, 255, 230), 0, None), _dot(14, (255, 255, 255, 230)),
                _text_layer(text.lower(), f2, (255, 255, 255, 235), 0, None)]
        W_ = max(r.width for r in rows) + 24; H_ = sum(r.height for r in rows) + 24
        out = Image.new('RGBA', (W_, H_), (0, 0, 0, 0)); y = 12
        for r in rows: out.alpha_composite(r, ((W_ - r.width) // 2, y)); y += r.height - 4
        glow = out.filter(ImageFilter.GaussianBlur(5)); base = Image.new('RGBA', out.size, (0, 0, 0, 0))
        base.alpha_composite(glow); base.alpha_composite(out)
        return base
    raise ValueError(style)


WATERMARK_Y = {'geo_lower': 0.955, 'hand_caps': 0.955, 'tiny_italic': 0.955, 'spaced_caps': 0.972, 'round_lower': 0.962, 'hand_round': 0.962, 'stack_glow': 0.975}     # 水印底边在画面高度的位置，没写的贴底


def plane_text(text, size=120, color=(255, 255, 255, 255), outline=(0, 0, 0, 255), ow=8, kind='bold'):
    """贴在平面上的字（地面、墙面、屏幕、叶面）：先画成平面图，再由渲染按透视贴到跟踪到的四边形上。"""
    return _text_layer(text, font(kind, size), color, ow, outline)


def border_mask(style):
    """边框：返回 (内容缩放比例, 圆角半径)。"""
    return {'rounded_black': (0.985, 55), 'thin_black': (0.965, 24)}[style]

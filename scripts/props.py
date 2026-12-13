"""拟物道具：黑胶唱片、唱片封套等「看起来像真东西」的包装素材，全部用代码画（不用 AI 生成、不用外部图片）。

质感的来源：真实材质的分层（底色 + 细纹理 + 结构线 + 高光 + 阴影），先在 2 倍尺寸上画再缩小抗锯齿。
样式对照 ODD《富士山下》8.07 秒的唱片和封套（逐帧记录/a5_fuji.md §3.8）。
"""
import math
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from common import find_font


def _noise(h, w, scale, rng):
    """平滑噪声：低分辨率随机数放大，scale 越大斑块越大。"""
    small = rng.random((max(2, h // scale), max(2, w // scale))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


# ---------------------------------------------------------------- 黑胶唱片

def vinyl_disc(D, sheen_angle=-35.0, seed=8):
    """一张黑胶（不含中心孔里的画面）：哑光黑底 + 细密沟槽 + 5 道分隔曲目的亮纹 + 纯黑标签环 + 两道对称的扇形反光 + 外缘高光。
    返回 (rgb uint8, alpha float, 孔半径像素)，尺寸 D×D；中心孔直径 0.44D、纯黑标签环直径 0.6D（原片实测），孔里 alpha 为 0，由调用方填上一镜画面。"""
    D = max(16, int(D)); R = D / 2
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:D, 0:D].astype(np.float32)
    dx, dy = xx - R + 0.5, (yy - R + 0.5) / 0.985          # 略扁一点，像带透视
    r = np.hypot(dx, dy) / R
    th = np.arctan2(dy, dx)
    hole_r, label_r = 0.44, 0.60
    groove = (r >= label_r) & (r <= 0.985)
    base = np.full((D, D), 15.0, np.float32)
    # 细沟槽：高频同心纹 + 一点径向不均匀
    base += groove * (2.2 * np.sin(r * D * 0.9) + 2.0 * _noise(D, D, 40, rng))
    base += groove * 4.0 * np.sin(r * D * 0.12)               # 宽一点的明暗起伏，像不同曲目的刻纹密度
    # 曲目分隔：5 道略亮的细环
    for rr in (0.67, 0.74, 0.81, 0.88, 0.94):
        band = np.exp(-((r - rr) * D / 2.2) ** 2)
        base += band * 26
    # 扇形反光：沟槽各向异性反射，两道对称的亮楔（cos(2θ) 的高次幂），越靠外越亮
    a = math.radians(sheen_angle)
    sheen = np.cos(2 * (th - a)) ** 2
    sheen = np.clip(sheen, 0, 1) ** 10 * groove * (0.35 + 0.65 * r)
    base += sheen * 70
    # 标签环：纯黑哑光，内外边各一道细高光
    label = (r >= hole_r) & (r < label_r)
    base = np.where(label, 9.0, base)
    base += np.exp(-((r - label_r) * D / 1.6) ** 2) * 18 + np.exp(-((r - hole_r) * D / 1.4) ** 2) * 30
    # 外缘：一圈斜面高光
    base += np.exp(-((r - 0.975) * D / 2.0) ** 2) * 40 * (0.6 + 0.4 * np.cos(th - a))
    rgb = np.stack([base, base, base * 1.04], -1).clip(0, 255).astype(np.uint8)
    alpha = np.clip((1.0 - r) * R + 0.5, 0, 1) * np.clip((r - hole_r) * R + 0.5, 0, 1)
    return rgb, alpha.astype(np.float32), hole_r * R


# ---------------------------------------------------------------- 唱片封套

def _paper(size, rng):
    """米白旧纸：底色 + 大块水渍 + 细颗粒 + 边缘压暗 + 两道浅折痕。"""
    h = w = size
    base = np.empty((h, w, 3), np.float32); base[:] = (236, 229, 212)
    stain = _noise(h, w, 60, rng) - 0.5
    grain = rng.normal(0, 1, (h, w)).astype(np.float32)
    base += stain[..., None] * np.array((-16, -18, -26), np.float32)
    base += grain[..., None] * 4.5
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    vig = ((xx / w - 0.5) ** 2 + (yy / h - 0.5) ** 2)
    base -= vig[..., None] * np.array((38, 42, 52), np.float32)
    for k in range(2):
        x0 = rng.uniform(0.2, 0.8) * w
        fold = np.exp(-((xx - x0 - (yy - h / 2) * rng.uniform(-0.2, 0.2)) / 2.5) ** 2)
        base -= fold[..., None] * 10
    return Image.fromarray(base.clip(0, 255).astype(np.uint8)).convert('RGBA')


def _blob(d, cx, cy, r, rng, fill, spikes=14):
    """墨溅主体：带随机起伏的圆 + 向外甩出的尖刺。"""
    n = 90
    pts = []
    rough = rng.uniform(0.75, 1.15, 12)
    for i in range(n):
        t = 2 * math.pi * i / n
        k = np.interp(i / n * 12, range(12), rough) if i / n * 12 < 11 else rough[-1]
        pts.append((cx + math.cos(t) * r * k, cy + math.sin(t) * r * k * 0.85))
    d.polygon(pts, fill=fill)
    for _ in range(spikes):
        t = rng.uniform(0, 2 * math.pi); L = r * rng.uniform(1.1, 2.0); wd = r * rng.uniform(0.05, 0.12)
        p1 = (cx + math.cos(t) * r * 0.7, cy + math.sin(t) * r * 0.6)
        p2 = (cx + math.cos(t) * L, cy + math.sin(t) * L * 0.85)
        nx, ny = -math.sin(t) * wd, math.cos(t) * wd
        d.polygon([(p1[0] + nx, p1[1] + ny), (p1[0] - nx, p1[1] - ny), p2], fill=fill)
        d.ellipse([p2[0] - wd * 0.8, p2[1] - wd * 0.8, p2[0] + wd * 0.8, p2[1] + wd * 0.8], fill=fill)
    for _ in range(26):
        t = rng.uniform(0, 2 * math.pi); L = r * rng.uniform(1.1, 2.0); s = r * rng.uniform(0.015, 0.06)
        x, y = cx + math.cos(t) * L, cy + math.sin(t) * L * 0.85
        d.ellipse([x - s, y - s, x + s, y + s], fill=fill)
    # 往下流的滴痕
    for _ in range(5):
        x = cx + rng.uniform(-0.6, 0.6) * r; y0 = cy + r * 0.5; L = r * rng.uniform(0.4, 1.1); wd = r * rng.uniform(0.03, 0.06)
        d.rounded_rectangle([x - wd, y0, x + wd, y0 + L], radius=wd, fill=fill)
        d.ellipse([x - wd * 1.6, y0 + L - wd, x + wd * 1.6, y0 + L + wd * 2.2], fill=fill)


def _metal_poly(img, pts, axis_a, axis_b, width):
    """金属件：沿轴线（axis_a→axis_b）方向打光——中间一条亮脊、两侧渐暗、边缘再提一道细高光，像抛光的不锈钢；外加深色描边。"""
    W, H = img.size
    m = Image.new('L', (W, H), 0); ImageDraw.Draw(m).polygon(pts, fill=255)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ux, uy = axis_b[0] - axis_a[0], axis_b[1] - axis_a[1]; L = math.hypot(ux, uy) or 1; ux, uy = ux / L, uy / L
    n = ((xx - axis_a[0]) * -uy + (yy - axis_a[1]) * ux) / max(1.0, width)
    along = ((xx - axis_a[0]) * ux + (yy - axis_a[1]) * uy) / L
    v = 0.35 + 0.55 * np.exp(-((n + 0.25) / 0.35) ** 2) + 0.25 * np.exp(-((np.abs(n) - 0.9) / 0.12) ** 2) + 0.1 * np.sin(along * 9)
    v = np.clip(v, 0, 1.15)
    col = np.stack([95 + 160 * v, 98 + 160 * v, 106 + 155 * v, np.array(m, np.float32)], -1).clip(0, 255).astype(np.uint8)
    img.alpha_composite(Image.fromarray(col, 'RGBA'))
    ImageDraw.Draw(img).line(pts + [pts[0]], fill=(55, 57, 62, 255), width=max(2, W // 350))


def _scissors(size, rng):
    """银色剪刀（斜放、微微张开）：两片锥形刀刃 + 两个粗圆环把手 + 中间螺丝，金属沿刀身方向打光，带落地阴影。"""
    S = size
    lay = Image.new('RGBA', (S, S), (0, 0, 0, 0))
    cx, cy = S * 0.47, S * 0.50
    parts = []
    for ang, length in ((-52, S * 0.40), (-74, S * 0.38)):
        a = math.radians(ang); ux, uy = math.cos(a), math.sin(a); nx, ny = -uy, ux; wd = S * 0.05
        tip = (cx + ux * length, cy + uy * length)
        poly = [(cx - ux * wd + nx * wd * 0.9, cy - uy * wd + ny * wd * 0.9), (tip[0] + nx * wd * 0.12, tip[1] + ny * wd * 0.12),
                tip, (cx - ux * wd - nx * wd * 0.55, cy - uy * wd - ny * wd * 0.55)]
        parts.append(('blade', poly, (cx, cy), tip, wd))
    rings = []
    for ang in (128, 158):
        a = math.radians(ang)
        hx, hy = cx + math.cos(a) * S * 0.25, cy + math.sin(a) * S * 0.25
        rings.append((hx, hy, S * 0.10, S * 0.075, ang))
        ux, uy = math.cos(a), math.sin(a); nx, ny = -uy, ux; wd = S * 0.024
        neck_end = (hx - ux * S * 0.08, hy - uy * S * 0.06)
        parts.append(('neck', [(cx + nx * wd, cy + ny * wd), (neck_end[0] + nx * wd, neck_end[1] + ny * wd),
                               (neck_end[0] - nx * wd, neck_end[1] - ny * wd), (cx - nx * wd, cy - ny * wd)], (cx, cy), neck_end, wd))
    # 阴影
    sh = Image.new('L', (S, S), 0); sd = ImageDraw.Draw(sh); off = (S * 0.025, S * 0.03)
    for _, poly, *_ in parts: sd.polygon([(x + off[0], y + off[1]) for x, y in poly], fill=110)
    for hx, hy, rx, ry, _ in rings:
        sd.ellipse([hx - rx + off[0], hy - ry + off[1], hx + rx + off[0], hy + ry + off[1]], outline=110, width=int(S * 0.03))
    sh = sh.filter(ImageFilter.GaussianBlur(S * 0.014))
    shadow = Image.new('RGBA', (S, S), (45, 32, 20, 0)); shadow.putalpha(sh)
    lay.alpha_composite(shadow)
    for kind, poly, a0, a1, wd in parts:
        if kind == 'neck': _metal_poly(lay, poly, a0, a1, wd)
    # 把手圆环：分几圈画出立体的管状金属
    for hx, hy, rx, ry, ang in rings:
        w = int(S * 0.03)
        ring = Image.new('RGBA', (S, S), (0, 0, 0, 0)); rd = ImageDraw.Draw(ring)
        for j, c in enumerate((70, 120, 175, 225, 175, 120)):
            k = j * w / 6
            rd.ellipse([hx - rx + k, hy - ry + k, hx + rx - k, hy + ry - k], outline=(c, c + 2, c + 8, 255), width=max(1, int(w / 6) + 1))
        rd.arc([hx - rx + w * 0.3, hy - ry + w * 0.3, hx + rx - w * 0.3, hy + ry - w * 0.3], 190, 280, fill=(250, 251, 253, 255), width=max(1, w // 5))
        lay.alpha_composite(ring)
    for kind, poly, a0, a1, wd in parts:
        if kind == 'blade': _metal_poly(lay, poly, a0, a1, wd)
    d = ImageDraw.Draw(lay); r = S * 0.022
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(130, 132, 138, 255), outline=(55, 55, 60, 255), width=max(1, S // 400))
    d.ellipse([cx - r * 0.5, cy - r * 0.5, cx + r * 0.05, cy + r * 0.05], fill=(240, 241, 245, 255))
    return lay


def _film_strip(length, height, thumbs, rng):
    """一段黑色电影胶片：两侧齿孔 + 中间若干画格（放素材缩略图，做旧成棕褐色）。"""
    st = Image.new('RGBA', (int(length), int(height)), (22, 21, 20, 255))
    d = ImageDraw.Draw(st)
    hole_w, hole_h = height * 0.09, height * 0.11; gap = hole_w * 2.1
    x = gap * 0.5
    while x < length - hole_w:
        for y in (height * 0.05, height - height * 0.05 - hole_h):
            d.rounded_rectangle([x, y, x + hole_w, y + hole_h], radius=hole_w * 0.25, fill=(226, 214, 190, 255))
        x += gap
    fh = height * 0.62; fw = fh * 1.25; y0 = (height - fh) / 2
    x = fw * 0.15; i = 0
    while x + fw < length:
        if thumbs:
            t = thumbs[i % len(thumbs)]
            g = cv2.cvtColor(cv2.resize(t, (int(fw), int(fh)), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32)
            sep = np.stack([g * 0.95 + 25, g * 0.80 + 18, g * 0.60 + 10], -1).clip(0, 255).astype(np.uint8)
            st.paste(Image.fromarray(sep), (int(x), int(y0)))
        else:
            d.rectangle([x, y0, x + fw, y0 + fh], fill=(120, 100, 80, 255))
        x += fw * 1.12; i += 1
    return st


def record_sleeve(size, thumbs=None, seed=11):
    """拼贴风唱片封套（对照 ODD 原片）：米白旧纸 + 两条半透明纸胶带和扣眼 + 红色墨溅 + 五线谱和音符 + 斜放的电影胶片（画格里是素材缩略图）
    + 银色剪刀剪开胶片。返回 RGBA，正方形边长 size。"""
    rng = np.random.default_rng(seed)
    S2 = int(size * 2)
    img = _paper(S2, rng)
    d = ImageDraw.Draw(img)
    # 纸胶带 + 扣眼（左上、右下）
    for (cx, cy, ang) in ((0.12, 0.12, -38), (0.88, 0.9, -38)):
        tape = Image.new('RGBA', (int(S2 * 0.5), int(S2 * 0.11)), (250, 244, 228, 120))
        tape = tape.rotate(-ang, expand=True, resample=Image.BICUBIC)
        img.alpha_composite(tape, (int(cx * S2 - tape.width / 2), int(cy * S2 - tape.height / 2)))
        r = S2 * 0.032; x, y = cx * S2 + (S2 * 0.04 if cx < 0.5 else -S2 * 0.04), cy * S2
        d.ellipse([x - r, y - r, x + r, y + r], fill=(178, 172, 160, 255), outline=(120, 114, 104, 255), width=max(2, S2 // 220))
        d.ellipse([x - r * 0.45, y - r * 0.45, x + r * 0.45, y + r * 0.45], fill=(235, 229, 214, 255))
    # 五线谱
    for k in range(2):
        y0 = S2 * (0.36 + 0.36 * k); amp = S2 * 0.03
        for j in range(5):
            pts = [(x, y0 + j * S2 * 0.016 + amp * math.sin(x / S2 * 3 + k)) for x in np.linspace(0, S2, 60)]
            d.line(pts, fill=(70, 66, 60, 170), width=max(1, S2 // 500))
    # 红色墨溅
    ink = Image.new('RGBA', (S2, S2), (0, 0, 0, 0))
    _blob(ImageDraw.Draw(ink), S2 * 0.40, S2 * 0.50, S2 * 0.21, rng, (190, 22, 30, 255), spikes=7)
    inkm = np.array(ink)[..., 3].astype(np.float32) / 255
    tex = _noise(S2, S2, 18, rng)
    inkarr = np.array(ink).astype(np.float32)
    inkarr[..., :3] = np.stack([170 + 40 * tex, 15 + 20 * tex, 22 + 18 * tex], -1)
    inkarr[..., 3] = inkm * 235
    img.alpha_composite(Image.fromarray(inkarr.astype(np.uint8), 'RGBA'))
    # 电影胶片（斜放）
    strip = _film_strip(S2 * 1.4, S2 * 0.17, thumbs or [], rng).rotate(20, expand=True, resample=Image.BICUBIC)
    img.alpha_composite(strip, (int(S2 / 2 - strip.width / 2), int(S2 * 0.47 - strip.height / 2)))
    # 音符
    try:
        mf = ImageFont.truetype(find_font('Apple Symbols.ttf', 'DejaVuSans.ttf', 'NotoSansSymbols*'), int(S2 * 0.075))
        for _ in range(9):
            ch = rng.choice(['♪', '♫', '♩', '♬'])
            x, y = rng.uniform(0.05, 0.9) * S2, rng.uniform(0.15, 0.85) * S2
            d.text((x, y), ch, font=mf, fill=(28, 26, 24, 255))
    except Exception:
        pass
    # 剪刀
    img.alpha_composite(_scissors(S2, rng))
    out = img.resize((size, size), Image.LANCZOS)
    return out


def drop_shadow(img, blur=10, offset=(6, 8), opacity=0.45):
    """给贴图加柔和投影，返回带边距的新 RGBA 和贴图在其中的偏移。"""
    pad = blur * 3
    W, H = img.width + pad * 2, img.height + pad * 2
    sh = Image.new('L', (W, H), 0)
    sh.paste(img.split()[3].point(lambda a: int(a * opacity)), (pad + offset[0], pad + offset[1]))
    sh = sh.filter(ImageFilter.GaussianBlur(blur))
    out = Image.new('RGBA', (W, H), (0, 0, 0, 0)); out.putalpha(sh)
    out.alpha_composite(img, (pad, pad))
    return out, pad


# ---------------------------------------------------------------- 通用小工具

def _font(names, size):
    return ImageFont.truetype(find_font(*names), int(size))


SANS = ('PingFang.ttc', 'NotoSansCJK*-Medium*', 'NotoSansCJK*', 'NotoSansSC*', 'wqy-microhei.ttc')
SANS_LATIN = ('SFNS.ttf', 'Helvetica.ttc', 'DejaVuSans.ttf')
SERIF_CN = ('Songti.ttc', 'NotoSerifCJK*', 'NotoSerifSC*')
SERIF_EN = ('Times New Roman.ttf', 'Times.ttc', 'STIXTwoText.ttf', 'DejaVuSerif.ttf')
EMOJI_FONT = ('Apple Color Emoji.ttc', 'NotoColorEmoji.ttf')


def emoji(ch, size):
    """系统彩色 emoji 渲染成 RGBA（Apple Color Emoji 只有 160 号位图，先画 160 再缩放）。"""
    f = ImageFont.truetype(find_font(*EMOJI_FONT), 160)
    im = Image.new('RGBA', (200, 200), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((100, 100), ch, font=f, embedded_color=True, anchor='mm')
    bb = im.getbbox() or (0, 0, 200, 200)
    im = im.crop(bb)
    s = size / max(im.size)
    return im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)


def _ss(fn, w, h, k=2):
    """2 倍超采样画图：fn(draw, img, k) 在 (w*k, h*k) 上画，最后缩回 (w, h)。"""
    im = Image.new('RGBA', (int(w * k), int(h * k)), (0, 0, 0, 0))
    fn(ImageDraw.Draw(im), im, k)
    return im.resize((int(w), int(h)), Image.LANCZOS)


def _handset(d, cx, cy, r, color, hang=False):
    """电话听筒图标：中间一段弯把手，两端是加粗的听筒和话筒；接听是斜放，挂断转成横放朝下。"""
    rot = 180 if hang else 135
    c, s_ = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    def P(x, y): return (cx + x * c - y * s_, cy + x * s_ + y * c)
    d.line([P(-r * 0.75, -r * 0.15), P(-r * 0.3, -r * 0.45), P(r * 0.3, -r * 0.45), P(r * 0.75, -r * 0.15)], fill=color, width=int(r * 0.42), joint='curve')
    for sx in (-1, 1):
        q = [P(sx * r * 0.55, -r * 0.35), P(sx * r * 1.0, -r * 0.05), P(sx * r * 0.85, r * 0.35), P(sx * r * 0.45, r * 0.15)]
        d.polygon(q, fill=color)


# ---------------------------------------------------------------- iOS 系统界面（moment 开场）

def ios_call_banner(w, caller='ODD'):
    """来电横幅（灵动岛来电）：纯黑胶囊，宽:高 ≈ 50:7（按画面算），左头像紫灰圆 + 白字大写首字母，名字，右侧红挂断、绿接听圆钮。"""
    h = w * 0.19
    def fn(d, im, k):
        W_, H_ = im.size
        d.rounded_rectangle([0, 0, W_ - 1, H_ - 1], radius=H_ / 2, fill=(0, 0, 0, 255))
        r = H_ * 0.36; cx = H_ * 0.5
        d.ellipse([cx - r, H_ / 2 - r, cx + r, H_ / 2 + r], fill=(41, 38, 57, 255))
        d.text((cx, H_ / 2), caller[:1].upper(), font=_font(SANS_LATIN, r * 1.1), fill=(255, 255, 255, 255), anchor='mm')
        d.text((cx + r * 1.5, H_ / 2), caller, font=_font(SANS_LATIN, H_ * 0.22), fill=(255, 255, 255, 255), anchor='lm')
        br = H_ * 0.31
        for i, (col, hang) in enumerate((((225, 65, 70, 255), True), ((80, 190, 95, 255), False))):
            bx = W_ - H_ * 0.5 - (1 - i) * br * 2.9
            d.ellipse([bx - br, H_ / 2 - br, bx + br, H_ / 2 + br], fill=col)
            _handset(d, bx, H_ / 2, br * 0.5, (255, 255, 255, 255), hang)
    return _ss(fn, w, h)


def ios_music_card(w, cover=None, song='', artist=''):
    """锁屏音乐卡：磨砂深灰半透明圆角卡（宽:高 ≈ 36:31），左上圆角封面，右上 AirPlay，歌名、歌手，底部 ⏪ ⏸ ⏩。没有进度条（原片就没有）。"""
    h = w * 0.86
    def fn(d, im, k):
        W_, H_ = im.size
        d.rounded_rectangle([0, 0, W_ - 1, H_ - 1], radius=W_ * 0.12, fill=(84, 84, 94, 235))
        cs = W_ * 0.26; m = W_ * 0.09
        if cover is not None:
            c = Image.fromarray(cv2.resize(cover, (int(cs), int(cs)), interpolation=cv2.INTER_AREA)).convert('RGBA')
            mk = Image.new('L', c.size, 0); ImageDraw.Draw(mk).rounded_rectangle([0, 0, c.width - 1, c.height - 1], radius=cs * 0.15, fill=255)
            im.paste(c, (int(m), int(m)), mk)
        else:
            d.rounded_rectangle([m, m, m + cs, m + cs], radius=cs * 0.15, fill=(120, 110, 160, 255))
        ar = W_ * 0.135; ax, ay = W_ - m - ar, m + ar
        d.ellipse([ax - ar, ay - ar, ax + ar, ay + ar], fill=(60, 60, 68, 255))
        for i, rr in enumerate((0.55, 0.35)):
            d.arc([ax - ar * rr, ay - ar * rr - ar * 0.1, ax + ar * rr, ay + ar * rr - ar * 0.1], 200, 340, fill=(255, 255, 255, 255), width=max(2, int(ar * 0.1)))
        d.polygon([(ax, ay + ar * 0.1), (ax - ar * 0.3, ay + ar * 0.55), (ax + ar * 0.3, ay + ar * 0.55)], fill=(255, 255, 255, 255))
        fs = H_ * 0.075
        d.text((m, m + cs + H_ * 0.06), song, font=_font(SANS, fs), fill=(255, 255, 255, 255))
        d.text((m, m + cs + H_ * 0.06 + fs * 1.35), artist, font=_font(SANS, fs), fill=(255, 255, 255, 150))
        by = H_ * 0.84; s = H_ * 0.065
        for cx, kind in ((W_ * 0.22, 'prev'), (W_ * 0.5, 'pause'), (W_ * 0.78, 'next')):
            if kind == 'pause':
                for dx in (-s * 0.45, s * 0.45):
                    d.rounded_rectangle([cx + dx - s * 0.18, by - s * 1.0, cx + dx + s * 0.18, by + s * 1.0], radius=s * 0.15, fill=(255, 255, 255, 255))
            else:
                sg = 1 if kind == 'next' else -1
                for o in (-s * 0.55, s * 0.45):
                    x0 = cx + o * sg
                    d.polygon([(x0 - s * 0.55 * sg, by - s * 0.6), (x0 - s * 0.55 * sg, by + s * 0.6), (x0 + s * 0.45 * sg, by)], fill=(255, 255, 255, 255))
    return _ss(fn, w, h)


def ios_focus_pill(w, text='专注模式'):
    """专注模式胶囊：浅一档的磨砂灰全圆角，左侧深灰圆里白色证件小人图标，右侧白字和小箭头。"""
    h = w / 3.0
    def fn(d, im, k):
        W_, H_ = im.size
        d.rounded_rectangle([0, 0, W_ - 1, H_ - 1], radius=H_ / 2, fill=(97, 94, 101, 240))
        r = H_ * 0.33; cx = H_ * 0.5
        d.ellipse([cx - r, H_ / 2 - r, cx + r, H_ / 2 + r], fill=(60, 58, 64, 255))
        d.rounded_rectangle([cx - r * 0.55, H_ / 2 - r * 0.4, cx + r * 0.55, H_ / 2 + r * 0.45], radius=r * 0.12, outline=(255, 255, 255, 255), width=max(2, int(r * 0.12)))
        d.ellipse([cx - r * 0.18, H_ / 2 - r * 0.22, cx + r * 0.18, H_ / 2 + r * 0.12], fill=(255, 255, 255, 255))
        d.text((cx + r * 1.6, H_ / 2), text + ' ⌃', font=_font(SANS, H_ * 0.26), fill=(255, 255, 255, 255), anchor='lm')
    return _ss(fn, w, h)


def _wechat_icon(d, x, y, s):
    d.rounded_rectangle([x, y, x + s, y + s], radius=s * 0.22, fill=(40, 190, 90, 255))
    d.ellipse([x + s * 0.12, y + s * 0.2, x + s * 0.68, y + s * 0.62], fill=(255, 255, 255, 255))
    d.ellipse([x + s * 0.38, y + s * 0.38, x + s * 0.88, y + s * 0.78], fill=(255, 255, 255, 255), outline=(40, 190, 90, 255), width=max(1, int(s * 0.04)))
    for ex, ey in ((0.3, 0.38), (0.48, 0.38), (0.55, 0.55), (0.7, 0.55)):
        d.ellipse([x + s * ex - s * 0.035, y + s * ey - s * 0.035, x + s * ex + s * 0.035, y + s * ey + s * 0.035], fill=(40, 120, 60, 255))


def ios_wechat_banner(w, title='微信', body='你收到了一条微信消息'):
    """微信通知：纯黑胶囊（宽:高 ≈ 29:5），左侧绿色微信图标，两行字，右上「现在」。"""
    h = w * 0.17
    def fn(d, im, k):
        W_, H_ = im.size
        d.rounded_rectangle([0, 0, W_ - 1, H_ - 1], radius=H_ / 2, fill=(0, 0, 0, 255))
        s = H_ * 0.62; _wechat_icon(d, H_ * 0.25, (H_ - s) / 2, s)
        tx = H_ * 0.25 + s + H_ * 0.25
        d.text((tx, H_ * 0.3), title, font=_font(SANS, H_ * 0.24), fill=(255, 255, 255, 255), anchor='lm')
        d.text((tx, H_ * 0.66), body, font=_font(SANS, H_ * 0.2), fill=(170, 170, 175, 255), anchor='lm')
        d.text((W_ - H_ * 0.45, H_ * 0.3), '现在', font=_font(SANS, H_ * 0.17), fill=(150, 150, 155, 255), anchor='rm')
    return _ss(fn, w, h)


def ios_low_battery(w):
    """低电量提醒：近黑圆角矩形（宽:高 ≈ 49:11），左侧白字「20% Battery」+ 两行灰字，右侧红色电池带暗红外发光。"""
    h = w * 0.22
    def fn(d, im, k):
        W_, H_ = im.size
        d.rounded_rectangle([0, 0, W_ - 1, H_ - 1], radius=H_ * 0.4, fill=(6, 6, 8, 255))
        d.text((H_ * 0.35, H_ * 0.3), '20% Battery', font=_font(SANS_LATIN, H_ * 0.2), fill=(255, 255, 255, 255), anchor='lm')
        f2 = _font(SANS_LATIN, H_ * 0.13)
        d.text((H_ * 0.35, H_ * 0.56), 'Tap to turn on Low Power', font=f2, fill=(150, 150, 155, 255), anchor='lm')
        d.text((H_ * 0.35, H_ * 0.74), 'Mode', font=f2, fill=(150, 150, 155, 255), anchor='lm')
        bx, by, bw, bh = W_ - H_ * 1.15, H_ * 0.32, H_ * 0.62, H_ * 0.34
        glow = Image.new('RGBA', im.size, (0, 0, 0, 0))
        ImageDraw.Draw(glow).rounded_rectangle([bx - 6 * k, by - 6 * k, bx + bw + 6 * k, by + bh + 6 * k], radius=bh * 0.3, fill=(150, 20, 25, 160))
        im.alpha_composite(glow.filter(ImageFilter.GaussianBlur(6 * k)))
        d.rounded_rectangle([bx, by, bx + bw, by + bh], radius=bh * 0.28, outline=(220, 30, 40, 255), width=max(2, int(bh * 0.1)))
        d.rounded_rectangle([bx + bh * 0.15, by + bh * 0.2, bx + bw * 0.32, by + bh * 0.8], radius=bh * 0.12, fill=(220, 30, 40, 255))
        d.rounded_rectangle([bx + bw, by + bh * 0.33, bx + bw + bh * 0.12, by + bh * 0.67], radius=bh * 0.05, fill=(220, 30, 40, 255))
    return _ss(fn, w, h)


def crab_frames(w):
    """卡通小螃蟹 3 帧（钳子一开一合、身体微晃），像 GIF 贴纸：红身黑描边、米黄肚皮、白眼黑瞳、两只大钳 6 条腿。"""
    frames = []
    for i, (claw, sway) in enumerate(((0.0, -2), (0.35, 0), (0.15, 2))):
        h = w * 0.8
        def fn(d, im, k, claw=claw, sway=sway):
            W_, H_ = im.size; lw = max(2, int(3 * k * W_ / 300))
            cx, cy = W_ / 2 + sway * k, H_ * 0.62
            for side in (-1, 1):
                for j in range(3):
                    x0 = cx + side * W_ * 0.2; y0 = cy + H_ * 0.05 + j * H_ * 0.06
                    d.line([(x0, y0), (x0 + side * W_ * 0.17, y0 + H_ * 0.08 + j * H_ * 0.02)], fill=(20, 15, 15, 255), width=lw * 2)
                    d.line([(x0, y0), (x0 + side * W_ * 0.17, y0 + H_ * 0.08 + j * H_ * 0.02)], fill=(200, 40, 30, 255), width=lw)
                ax, ay = cx + side * W_ * 0.33, cy - H_ * 0.22
                d.line([(cx + side * W_ * 0.18, cy - H_ * 0.02), (ax, ay + H_ * 0.08)], fill=(20, 15, 15, 255), width=lw * 3)
                d.line([(cx + side * W_ * 0.18, cy - H_ * 0.02), (ax, ay + H_ * 0.08)], fill=(200, 40, 30, 255), width=lw * 2)
                r = W_ * 0.11
                d.pieslice([ax - r, ay - r, ax + r, ay + r], -90 + side * 20 + claw * 60, 180 + side * 20 - claw * 60 if side > 0 else 180, fill=(200, 40, 30, 255), outline=(20, 15, 15, 255), width=lw)
            d.ellipse([cx - W_ * 0.26, cy - H_ * 0.2, cx + W_ * 0.26, cy + H_ * 0.18], fill=(200, 40, 30, 255), outline=(20, 15, 15, 255), width=lw)
            d.ellipse([cx - W_ * 0.17, cy - H_ * 0.02, cx + W_ * 0.17, cy + H_ * 0.15], fill=(240, 220, 140, 255), outline=(20, 15, 15, 255), width=lw)
            d.arc([cx - W_ * 0.07, cy + H_ * 0.0, cx + W_ * 0.07, cy + H_ * 0.09], 20, 160, fill=(20, 15, 15, 255), width=lw)
            for side in (-1, 1):
                ex, ey, er = cx + side * W_ * 0.1, cy - H_ * 0.28, W_ * 0.065
                d.line([(ex, ey + er), (ex, cy - H_ * 0.17)], fill=(20, 15, 15, 255), width=lw)
                d.ellipse([ex - er, ey - er, ex + er, ey + er], fill=(255, 255, 255, 255), outline=(20, 15, 15, 255), width=lw)
                d.ellipse([ex - er * 0.4, ey - er * 0.2, ex + er * 0.4, ey + er * 0.6], fill=(15, 15, 15, 255))
        im = _ss(fn, w, h)
        sh, pad = drop_shadow(im, blur=max(2, int(w / 40)), offset=(int(w / 50), int(w / 40)), opacity=0.5)
        frames.append(sh)
    return frames


def snow_fill(w, h, rng, strength=1.0, gray=False):
    """彩色雪花：每个像素随机取高饱和色（洋红、蓝紫、绿、黄、青，整体偏洋红紫），再横向拉成 3-20px 的短线。"""
    pal = np.array([(230, 40, 200), (120, 60, 230), (60, 200, 90), (240, 220, 60), (60, 220, 230), (200, 60, 220)], np.float32)
    idx = rng.choice(len(pal), size=(h, max(1, w // 6)), p=[0.28, 0.24, 0.12, 0.1, 0.1, 0.16])
    tex = pal[idx]
    tex = cv2.resize(tex, (w, h), interpolation=cv2.INTER_NEAREST)
    shift = rng.integers(0, 6, size=h)
    for y in range(h): tex[y] = np.roll(tex[y], int(shift[y]), axis=0)
    if gray: tex = tex.mean(axis=2, keepdims=True).repeat(3, 2)
    return tex * strength


# ---------------------------------------------------------------- 富士山下开场

def wechat_card_3d(length, name='ODD', text='你收到了一条新消息', thickness=None):
    """3D 微信通知卡：白色胶囊正面（绿色微信图标 + 两行字），下方挤出一层灰色厚度，像立体卡片。返回 RGBA（未旋转）。"""
    h = length * 0.17
    th = thickness or max(4, int(length * 0.025))
    def fn(d, im, k):
        W_, H_ = im.size; t = th * k
        d.rounded_rectangle([0, t, W_ - 1, H_ - 1], radius=(H_ - t) / 2, fill=(178, 180, 186, 255))
        d.rounded_rectangle([0, 0, W_ - 1, H_ - 1 - t], radius=(H_ - t) / 2, fill=(246, 246, 248, 255))
        hh = H_ - t; s = hh * 0.62
        _wechat_icon(d, hh * 0.22, (hh - s) / 2, s)
        tx = hh * 0.22 + s + hh * 0.22
        d.text((tx, hh * 0.33), '微信', font=_font(SANS, hh * 0.24), fill=(20, 20, 22, 255), anchor='lm')
        d.text((tx, hh * 0.68), f'{name}：{text}', font=_font(SANS, hh * 0.21), fill=(90, 90, 96, 255), anchor='lm')
        d.text((W_ - hh * 0.4, hh * 0.33), '现在', font=_font(SANS, hh * 0.17), fill=(140, 140, 146, 255), anchor='rm')
    return _ss(fn, length, h + th)


def win95_window(w, h, content_rgb, title='ODD.exe'):
    """复古 Windows 95 窗口：浅灰斜面边框、海军蓝渐变标题栏（图标 + 点阵字标题 + 最小化/最大化/关闭三钮）、内容区放画面、底部状态栏和缩放手柄。
    返回 (RGBA, 关闭按钮中心坐标)。"""
    W_, H_ = int(w), int(h)
    im = Image.new('RGBA', (W_, H_), (192, 192, 192, 255)); d = ImageDraw.Draw(im)
    b = max(3, W_ // 160)
    d.line([(0, 0), (W_ - 1, 0)], fill=(255, 255, 255, 255), width=b); d.line([(0, 0), (0, H_ - 1)], fill=(255, 255, 255, 255), width=b)
    d.line([(0, H_ - 1), (W_ - 1, H_ - 1)], fill=(64, 64, 64, 255), width=b); d.line([(W_ - 1, 0), (W_ - 1, H_ - 1)], fill=(64, 64, 64, 255), width=b)
    tb = int(H_ * 0.055); x0, y0 = b * 2, b * 2
    grad = np.zeros((tb, W_ - 4 * b, 3), np.uint8)
    xs = np.linspace(0, 1, W_ - 4 * b)[None, :, None]
    grad[:] = (np.array((0, 0, 128)) * (1 - xs) + np.array((16, 132, 208)) * xs).astype(np.uint8)
    im.paste(Image.fromarray(grad), (x0, y0))
    pf = _font(('W95FA*', 'PressStart2P*', 'Monaco.ttf', 'DejaVuSansMono*'), tb * 0.5)
    ic = tb * 0.6
    d.rectangle([x0 + tb * 0.2, y0 + (tb - ic) / 2, x0 + tb * 0.2 + ic, y0 + (tb + ic) / 2], fill=(255, 255, 255, 255), outline=(0, 0, 0, 255))
    d.text((x0 + tb * 0.4 + ic, y0 + tb / 2), title, font=pf, fill=(255, 255, 255, 255), anchor='lm')
    bs = tb * 0.78; close = None
    for i, glyph in enumerate(('x', '□', '_')):
        bx = W_ - 2 * b - (i + 1) * (bs + tb * 0.08) - (tb * 0.12 if i == 0 else 0); by = y0 + (tb - bs) / 2
        d.rectangle([bx, by, bx + bs, by + bs], fill=(192, 192, 192, 255))
        d.line([(bx, by), (bx + bs, by)], fill=(255, 255, 255, 255), width=max(1, b // 2)); d.line([(bx, by), (bx, by + bs)], fill=(255, 255, 255, 255), width=max(1, b // 2))
        d.line([(bx, by + bs), (bx + bs, by + bs)], fill=(64, 64, 64, 255), width=max(1, b // 2)); d.line([(bx + bs, by), (bx + bs, by + bs)], fill=(64, 64, 64, 255), width=max(1, b // 2))
        if glyph == 'x':
            m = bs * 0.28
            d.line([(bx + m, by + m), (bx + bs - m, by + bs - m)], fill=(0, 0, 0, 255), width=max(2, int(bs * 0.12)))
            d.line([(bx + bs - m, by + m), (bx + m, by + bs - m)], fill=(0, 0, 0, 255), width=max(2, int(bs * 0.12)))
            close = (bx + bs / 2, by + bs / 2)
        elif glyph == '_':
            d.line([(bx + bs * 0.25, by + bs * 0.72), (bx + bs * 0.6, by + bs * 0.72)], fill=(0, 0, 0, 255), width=max(2, int(bs * 0.12)))
        else:
            d.rectangle([bx + bs * 0.22, by + bs * 0.22, bx + bs * 0.78, by + bs * 0.75], outline=(0, 0, 0, 255), width=max(1, int(bs * 0.08)))
    sb = int(H_ * 0.04)
    cy0, cy1 = y0 + tb + b * 2, H_ - 2 * b - sb - b
    cx0, cx1 = 2 * b + b, W_ - 3 * b
    d.line([(cx0 - 2, cy0 - 2), (cx1 + 2, cy0 - 2)], fill=(64, 64, 64, 255), width=2); d.line([(cx0 - 2, cy0 - 2), (cx0 - 2, cy1 + 2)], fill=(64, 64, 64, 255), width=2)
    if content_rgb is not None:
        c = cv2.resize(content_rgb, (cx1 - cx0, cy1 - cy0), interpolation=cv2.INTER_AREA)
        im.paste(Image.fromarray(c), (cx0, cy0))
    d.rectangle([cx0, cy1 + b, cx1, H_ - 2 * b], fill=(192, 192, 192, 255))
    d.line([(cx0, cy1 + b), (cx1, cy1 + b)], fill=(128, 128, 128, 255), width=1)
    for i in range(3):
        o = sb * (0.25 + 0.22 * i)
        d.line([(cx1 - o, H_ - 2 * b), (cx1, H_ - 2 * b - o)], fill=(64, 64, 64, 255), width=max(1, b // 2))
    return im, close, (cx0, cy0, cx1, cy1)


def cursor_arrow(size):
    """像素风鼠标箭头：白底黑边。"""
    S = int(size)
    pts = [(0, 0), (0, 0.78), (0.2, 0.6), (0.34, 0.95), (0.46, 0.9), (0.33, 0.55), (0.6, 0.55)]
    def fn(d, im, k):
        P = [(x * S * k * 0.95 + k, y * S * k * 0.95 + k) for x, y in pts]
        d.polygon(P, fill=(255, 255, 255, 255), outline=(0, 0, 0, 255), width=max(2, int(S * k / 18)))
    return _ss(fn, S, S)


# ---------------------------------------------------------------- 苏州河：正在播放小组件

def ios_now_playing_widget(w, cover=None, song='', artist=''):
    """iOS 方形「正在播放」小组件：深色磨砂圆角方块，上半封面、下面歌名歌手和 ⏮ ⏸ ⏭。"""
    def fn(d, im, k):
        W_, H_ = im.size
        d.rounded_rectangle([0, 0, W_ - 1, H_ - 1], radius=W_ * 0.22, fill=(38, 38, 44, 238))
        m = W_ * 0.1; cs = W_ * 0.42
        if cover is not None:
            c = Image.fromarray(cv2.resize(cover, (int(cs), int(cs)), interpolation=cv2.INTER_AREA)).convert('RGBA')
            mk = Image.new('L', c.size, 0); ImageDraw.Draw(mk).rounded_rectangle([0, 0, c.width - 1, c.height - 1], radius=cs * 0.14, fill=255)
            im.paste(c, (int(m), int(m)), mk)
        d.text((m, m + cs + H_ * 0.06), song, font=_font(SANS, H_ * 0.085), fill=(255, 255, 255, 255))
        d.text((m, m + cs + H_ * 0.06 + H_ * 0.11), artist, font=_font(SANS, H_ * 0.075), fill=(255, 255, 255, 150))
        by = H_ * 0.87; s = H_ * 0.05
        for cx, kind in ((W_ * 0.25, 'prev'), (W_ * 0.5, 'pause'), (W_ * 0.75, 'next')):
            if kind == 'pause':
                for dx in (-s * 0.45, s * 0.45):
                    d.rectangle([cx + dx - s * 0.17, by - s, cx + dx + s * 0.17, by + s], fill=(255, 255, 255, 255))
            else:
                sg = 1 if kind == 'next' else -1
                d.polygon([(cx - s * 0.6 * sg, by - s * 0.7), (cx - s * 0.6 * sg, by + s * 0.7), (cx + s * 0.4 * sg, by)], fill=(255, 255, 255, 255))
                d.rectangle([cx + s * 0.45 * sg - s * 0.1, by - s * 0.7, cx + s * 0.45 * sg + s * 0.1, by + s * 0.7], fill=(255, 255, 255, 255))
    return _ss(fn, w, w)


# ---------------------------------------------------------------- 一年秋：黑色三叉生气符号

def anger_black(d_px, angle=0.0):
    """「气炸」符号（一年秋 3.4，对照原片 f47）：3 段带圆头的粗黑弧以 120° 间隔围着中心，
    每段弧的中点靠近中心、两端朝外翘（凹面朝外），中心留一点空；黑臂粗约直径 13%，外面一圈均匀白边约 5%。"""
    def fn(d, im, k):
        S = im.size[0]; cx = cy = S / 2
        bw, ow = S * 0.115, S * 0.045
        arms = []
        for i in range(3):
            a = math.radians(angle - 90 + i * 120)
            # 弧心在外 0.44S、半径 0.25S：弧中点离中心约 0.19S（中间留空），两端外翘，三段之间留缝
            px, py = cx + math.cos(a) * S * 0.44, cy + math.sin(a) * S * 0.44
            r = S * 0.25
            mid = math.degrees(a) + 180
            pts = [(px + math.cos(math.radians(mid + t)) * r, py + math.sin(math.radians(mid + t)) * r) for t in np.linspace(-40, 40, 60)]
            arms.append(pts)
        for col, wd in (((255, 255, 255, 255), bw + 2 * ow), ((12, 12, 12, 255), bw)):
            for pts in arms:                       # 圆头笔刷沿弧线一路盖章，没有接缝
                for x, y in pts:
                    d.ellipse([x - wd / 2, y - wd / 2, x + wd / 2, y + wd / 2], fill=col)
    return _ss(fn, d_px, d_px)


def soft_rgba(img, r):
    """预乘 alpha 的高斯柔化（直接糊 RGBA 会把透明处的黑色带进边缘）。"""
    a = np.array(img).astype(np.float32)
    a[..., :3] *= a[..., 3:4] / 255
    a = cv2.GaussianBlur(a, (0, 0), r)
    a[..., :3] = a[..., :3] / np.maximum(a[..., 3:4], 1e-3) * 255
    return Image.fromarray(a.clip(0, 255).astype(np.uint8), 'RGBA')

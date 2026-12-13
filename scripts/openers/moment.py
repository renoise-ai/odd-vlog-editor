"""moment（a4_moment）的开场轨道：A7 手机通知炸场。

界面卡、小螃蟹、彩色雪花都在本文件里画（props.py 里的旧版留给别的模板用）。
参数取自原片 f0-f38 逐帧实测（审计清单 逐帧记录/audit_phone-burst.md，拆片笔记 a4_moment.md §3.1-3.2），按 3:4 画面归一化。
"""
import math
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from common import FPS, find_font
import props
from .base import Track, interp_track, paste, _mat_scale, song_parts


def _rot(img, ang):
    """绕中心顺时针转 ang 度（和 base.paste 的转法一致），画布留足边距。"""
    if not ang: return img
    big = Image.new('RGBA', (img.width * 2 + 4, img.height * 2 + 4), (0, 0, 0, 0))
    big.alpha_composite(img, ((big.width - img.width) // 2, (big.height - img.height) // 2))
    big = big.rotate(-ang, resample=Image.BICUBIC)
    return big


# ======================================================================
# 字体：iOS 界面用 SF Pro（可变字体取字重）和苹方（ttc 里按序号取字重），找不到就退回 props 的通用字体
# ======================================================================

_PF_INDEX = {'Regular': 3, 'Medium': 7, 'Semibold': 11}       # PingFang.ttc 里简体中文各字重的序号


def _sf(size, weight='Regular'):
    try:
        f = ImageFont.truetype(find_font('SFNS.ttf'), int(size))
        f.set_variation_by_name(weight)
        return f
    except Exception:
        return props._font(props.SANS_LATIN, size)


def _pf(size, weight='Regular'):
    try:
        return ImageFont.truetype(find_font('PingFang.ttc'), int(size), index=_PF_INDEX[weight])
    except Exception:
        return props._font(props.SANS, size)


def _ss(fn, w, h, k=3):
    """3 倍超采样画图：fn(draw, img, k) 在 (w*k, h*k) 上画，最后缩回 (w, h)。"""
    im = Image.new('RGBA', (int(w * k), int(h * k)), (0, 0, 0, 0))
    fn(ImageDraw.Draw(im), im, k)
    return im.resize((int(w), int(h)), Image.LANCZOS)


# ======================================================================
# 卡片的公共质感：磨砂玻璃亮边、明暗渐变、黑卡深灰边、透视
# ======================================================================

def _glass(im, radius, k, base, top_rim=(168, 168, 176), bot_rim=(158, 158, 164)):
    """磨砂玻璃卡：不透明底色 + 左上亮右下暗的渐变（+20→-4）+ 内缩 1px 的 2-3px 浅色亮边（上沿更亮），
    原片音乐卡、专注胶囊 f20-f30 实测：卡面 85-100、左上 110-120、亮边上沿 138-171、下沿 150-166。"""
    W_, H_ = im.size
    yy, xx = np.mgrid[0:H_, 0:W_].astype(np.float32)
    g = 20 - 24 * (xx / W_ * 0.45 + yy / H_ * 0.55)
    face = np.clip(np.array(base, np.float32)[None, None] + g[..., None], 0, 255)
    mk = Image.new('L', im.size, 0)
    ImageDraw.Draw(mk).rounded_rectangle([0, 0, W_ - 1, H_ - 1], radius=radius, fill=255)
    rgba = np.dstack([face, np.array(mk, np.float32)]).astype(np.uint8)
    im.alpha_composite(Image.fromarray(rgba, 'RGBA'))
    # 亮边：上半用 top_rim、下半用 bot_rim，一条 2.5px 描边，再叠一条模糊的高光
    rim = Image.new('RGBA', im.size, (0, 0, 0, 0))
    ImageDraw.Draw(rim).rounded_rectangle([k, k, W_ - 1 - k, H_ - 1 - k], radius=radius - k, outline=top_rim + (255,), width=int(2.5 * k))
    ra = np.array(rim)
    lower = (np.arange(H_)[:, None] > H_ * 0.5)
    ra[..., :3] = np.where(lower[..., None], np.array(bot_rim, np.uint8), ra[..., :3])
    rim = Image.fromarray(ra, 'RGBA')
    sa = np.array(rim); sa[..., :3] = np.where(lower[..., None], np.array(bot_rim, np.uint8), np.array(top_rim, np.uint8)); sa[..., 3] = (np.array(rim.split()[3].filter(ImageFilter.GaussianBlur(1.2 * k))) * 0.6).astype(np.uint8)
    im.alpha_composite(Image.fromarray(sa, 'RGBA'))
    im.alpha_composite(rim)


def _soft(size, shape, box, color, blur):
    """柔边色块：整层铺满颜色、只把 alpha 模糊（PIL 直接模糊 RGBA 会在边缘混进黑色）。"""
    mk = Image.new('L', size, 0)
    if shape == 'ellipse': ImageDraw.Draw(mk).ellipse(box, fill=255)
    else: ImageDraw.Draw(mk).rounded_rectangle(box[0], radius=box[1], fill=255)
    out = Image.new('RGBA', size, tuple(color[:3]) + (255,))
    out.putalpha(mk.filter(ImageFilter.GaussianBlur(blur)))
    return out


def _dark_edge(d, W_, H_, radius, k):
    """黑卡外沿 1-1.5px 深灰边（原片来电、微信、低电量三张黑卡 f3-f30，约 (55-70)）。"""
    d.rounded_rectangle([k * 0.5, k * 0.5, W_ - 1 - k * 0.5, H_ - 1 - k * 0.5], radius=radius, outline=(62, 62, 66, 255), width=int(1.3 * k))


def _taper(img, left=0.0, right=0.0):
    """梯形透视：left / right 是那一端上下两个角各往里收的比例（按卡片高算）。"""
    if not left and not right: return img
    w, h = img.size
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[0, left * h], [w, right * h], [w, h - right * h], [0, h - left * h]])
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(np.array(img), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    return Image.fromarray(out, 'RGBA')


def _handset(size, color=(255, 255, 255, 255)):
    """iOS 电话听筒（横放、把手上拱、两端听筒朝下，即挂断键的样子），返回 RGBA；接听键把它转 135°。"""
    S = int(size * 4)
    im = Image.new('RGBA', (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = S / 2
    rx, ry, lw = S * 0.36, S * 0.22, S * 0.15
    d.arc([c - rx, c - ry * 0.6, c + rx, c + ry * 1.4], 196, 344, fill=color, width=int(lw))
    for sx in (-1, 1):                      # 两端听筒：圆角块，朝外下方
        x0 = c + sx * rx * 0.98
        q = [(x0 - sx * S * 0.02, c - S * 0.03), (x0 + sx * S * 0.11, c + S * 0.02), (x0 + sx * S * 0.08, c + S * 0.17), (x0 - sx * S * 0.12, c + S * 0.13)]
        d.polygon(q, fill=color)
        d.line(q + [q[0]], fill=color, width=int(S * 0.04), joint='curve')
    im = im.filter(ImageFilter.GaussianBlur(S * 0.006))
    return im.resize((int(size), int(size)), Image.LANCZOS)


# ======================================================================
# 五张系统界面卡（宽高比、颜色按原片 f12-f30 实测）
# ======================================================================

def ui_call(w, caller='ODD'):
    """来电横幅：纯黑胶囊（高:宽 0.2），左头像紫灰圆 (41,38,57) + 白色粗体首字母，名字 Medium；
    右侧红 (225,65,70) 挂断（听筒横放 ⌒）、绿 (80,190,95) 接听（听筒斜放）。"""
    h = w * 0.2
    def fn(d, im, k):
        W_, H_ = im.size
        d.rounded_rectangle([0, 0, W_ - 1, H_ - 1], radius=H_ / 2, fill=(0, 0, 0, 255))
        _dark_edge(d, W_, H_, H_ / 2, k)
        r = H_ * 0.33; cx = H_ * 0.52
        d.ellipse([cx - r, H_ / 2 - r, cx + r, H_ / 2 + r], fill=(41, 38, 57, 255))
        d.text((cx, H_ / 2), caller[:1].upper(), font=_sf(r * 1.15, 'Semibold'), fill=(255, 255, 255, 255), anchor='mm')
        d.text((cx + r * 1.55, H_ / 2), caller, font=_sf(H_ * 0.19, 'Medium'), fill=(255, 255, 255, 255), anchor='lm')
        br = H_ * 0.31
        gx = W_ - H_ * 0.62; rx_ = gx - br * 2 - H_ * 0.12
        for bx, col, rot in ((rx_, (225, 65, 70, 255), 0), (gx, (80, 190, 95, 255), 135)):
            d.ellipse([bx - br, H_ / 2 - br, bx + br, H_ / 2 + br], fill=col)
            hs = _handset(br * 1.15)
            if rot: hs = hs.rotate(-rot, resample=Image.BICUBIC)
            im.alpha_composite(hs, (int(bx - hs.width / 2), int(H_ / 2 - hs.height / 2)))
    return _ss(fn, w, h)


def _tri(d, pts, k, color=(255, 255, 255, 255)):
    """带小圆角的实心三角（多边形 + 同色圆角描边）。"""
    d.polygon(pts, fill=color)
    d.line(pts + [pts[0]], fill=color, width=max(1, int(1.6 * k)), joint='curve')


def ui_music(w, cover=None, song='', artist=''):
    """锁屏音乐卡：竖长磨砂卡（高:宽 1.16，f20 实测 390×454），左上圆角封面，右上 AirPlay，歌名（Medium）、歌手（60% 白），
    底部 ⏪ ⏸ ⏩。纵向：封面上沿 0.07H、歌名 0.43H、歌手 0.51H、按钮行 0.84H。"""
    h = w * 1.16
    def fn(d, im, k):
        W_, H_ = im.size
        _glass(im, W_ * 0.15, k, (86, 86, 95))
        d = ImageDraw.Draw(im)
        m = W_ * 0.08; cy0 = H_ * 0.07; cs = W_ * 0.3
        if cover is not None:
            c = Image.fromarray(cv2.resize(cover, (int(cs), int(cs)), interpolation=cv2.INTER_AREA)).convert('RGBA')
            mk = Image.new('L', c.size, 0); ImageDraw.Draw(mk).rounded_rectangle([0, 0, c.width - 1, c.height - 1], radius=cs * 0.15, fill=255)
            im.paste(c, (int(m), int(cy0)), mk)
        else:
            d.rounded_rectangle([m, cy0, m + cs, cy0 + cs], radius=cs * 0.15, fill=(120, 110, 160, 255))
        # AirPlay：比卡面亮一档的柔边圆底，三道下方开口的同心圆环 + 压在下半部的白色实心三角
        R = W_ * 0.16; ax, ay = W_ - m - R * 0.95, cy0 + cs / 2
        im.alpha_composite(_soft(im.size, 'ellipse', [ax - R, ay - R, ax + R, ay + R], (105, 110, 124), 2 * k))
        d = ImageDraw.Draw(im)
        oy = ay - R * 0.02
        for rr in (0.42, 0.30, 0.17):
            d.arc([ax - R * rr, oy - R * rr, ax + R * rr, oy + R * rr], 125, 415, fill=(255, 255, 255, 255), width=max(2, int(R * 0.065)))
        _tri(d, [(ax, oy + R * 0.06), (ax - R * 0.25, oy + R * 0.41), (ax + R * 0.25, oy + R * 0.41)], k)
        fs = H_ * 0.058
        d.text((m, H_ * 0.43), song, font=_pf(fs, 'Medium'), fill=(255, 255, 255, 255), anchor='lm')
        d.text((m, H_ * 0.51), artist, font=_pf(fs, 'Regular'), fill=(255, 255, 255, 153), anchor='lm')
        # 按钮行：暂停竖条宽 = 0.25 高、间隙 0.2 高；快进快退双三角带小圆角
        by = H_ * 0.84; ph = H_ * 0.115
        bw_, gap = ph * 0.25, ph * 0.2
        cx = W_ * 0.5
        for x0 in (cx - gap / 2 - bw_, cx + gap / 2):
            d.rounded_rectangle([x0, by - ph / 2, x0 + bw_, by + ph / 2], radius=bw_ * 0.3, fill=(255, 255, 255, 255))
        th = H_ * 0.072; tw = th * 0.82
        for cx, sg in ((W_ * 0.2, -1), (W_ * 0.8, 1)):
            for o in (-tw * 0.5, tw * 0.5):
                x0 = cx + o * sg
                _tri(d, [(x0 - tw * 0.5 * sg, by - th / 2), (x0 - tw * 0.5 * sg, by + th / 2), (x0 + tw * 0.5 * sg, by)], k)
    return _ss(fn, w, h)


def ui_focus(w, text='专注模式'):
    """专注模式胶囊（高:宽 0.46，f30 实测 250×115）：磨砂灰带亮边，左侧亮一档圆底 (136,137,139) 里白色实心证件卡
    （上沿小挂孔，内有深灰人像），右侧白字 + 灰色上下双箭头。"""
    h = w * 0.46
    def fn(d, im, k):
        W_, H_ = im.size
        _glass(im, H_ / 2, k, (92, 92, 97), top_rim=(158, 158, 162), bot_rim=(146, 146, 150))
        r = H_ * 0.33; cx, cy = H_ * 0.52, H_ / 2
        im.alpha_composite(_soft(im.size, 'ellipse', [cx - r, cy - r, cx + r, cy + r], (136, 137, 139), 1.5 * k))
        d = ImageDraw.Draw(im)
        iw, ih = r * 0.72, r * 1.0
        d.rounded_rectangle([cx - iw / 2, cy - ih / 2, cx + iw / 2, cy + ih / 2], radius=r * 0.1, fill=(255, 255, 255, 255))
        d.rounded_rectangle([cx - r * 0.15, cy - ih / 2 + r * 0.1, cx + r * 0.15, cy - ih / 2 + r * 0.17], radius=r * 0.03, fill=(110, 110, 115, 255))
        hr = r * 0.15
        d.ellipse([cx - hr, cy - r * 0.12 - hr, cx + hr, cy - r * 0.12 + hr], fill=(90, 90, 95, 255))
        d.chord([cx - r * 0.27, cy + r * 0.08, cx + r * 0.27, cy + r * 0.62], 180, 360, fill=(90, 90, 95, 255))
        f = _pf(H_ * 0.165, 'Medium')
        tx = cx + r * 1.5
        d.text((tx, cy), text, font=f, fill=(255, 255, 255, 255), anchor='lm')
        ax = tx + d.textlength(text, font=f) + H_ * 0.12
        ah, aw, gap, lw = H_ * 0.06, H_ * 0.05, H_ * 0.03, max(2, int(H_ * 0.022))
        for sg in (-1, 1):                  # 上下双箭头 ⌃⌄，手画
            yb = cy + sg * gap
            d.line([(ax - aw, yb), (ax, yb + sg * ah), (ax + aw, yb)], fill=(170, 170, 175, 255), width=lw, joint='curve')
    return _ss(fn, w, h)


def _wechat_icon(d, x, y, s):
    d.rounded_rectangle([x, y, x + s, y + s], radius=s * 0.22, fill=(40, 190, 90, 255))
    d.ellipse([x + s * 0.12, y + s * 0.2, x + s * 0.68, y + s * 0.62], fill=(255, 255, 255, 255))
    d.ellipse([x + s * 0.38, y + s * 0.38, x + s * 0.88, y + s * 0.78], fill=(255, 255, 255, 255), outline=(40, 190, 90, 255), width=max(1, int(s * 0.04)))
    for ex, ey in ((0.3, 0.38), (0.48, 0.38), (0.55, 0.55), (0.7, 0.55)):
        d.ellipse([x + s * ex - s * 0.035, y + s * ey - s * 0.035, x + s * ex + s * 0.035, y + s * ey + s * 0.035], fill=(40, 120, 60, 255))


def ui_wechat(w, title='微信', body='你收到了一条微信消息'):
    """微信通知：纯黑胶囊（高:宽 0.17），左侧绿色微信图标，标题白、正文灰两行，右上「现在」。"""
    h = w * 0.17
    def fn(d, im, k):
        W_, H_ = im.size
        d.rounded_rectangle([0, 0, W_ - 1, H_ - 1], radius=H_ / 2, fill=(0, 0, 0, 255))
        _dark_edge(d, W_, H_, H_ / 2, k)
        s = H_ * 0.6; _wechat_icon(d, H_ * 0.24, (H_ - s) / 2, s)
        tx = H_ * 0.24 + s + H_ * 0.22
        d.text((tx, H_ * 0.33), title, font=_pf(H_ * 0.22, 'Medium'), fill=(255, 255, 255, 255), anchor='lm')
        d.text((tx, H_ * 0.66), body, font=_pf(H_ * 0.19), fill=(175, 175, 180, 255), anchor='lm')
        d.text((W_ - H_ * 0.45, H_ * 0.33), '现在', font=_pf(H_ * 0.16), fill=(150, 150, 155, 255), anchor='rm')
    return _ss(fn, w, h)


def ui_battery(w):
    """低电量提醒（高:宽 0.31，f30 实测 529×165）：近黑圆角卡，左侧白字「20% Battery」+ 两行很暗的副标题 (72,72,76)；
    右侧电池是暗红实心胶囊 (80,5,16)、左端亮红电量条 (200,10,40)，外面一大块柔和暗红光晕（约图标 2 倍大）。"""
    h = w * 0.31
    def fn(d, im, k):
        W_, H_ = im.size
        rad = H_ * 0.32
        d.rounded_rectangle([0, 0, W_ - 1, H_ - 1], radius=rad, fill=(6, 6, 8, 255))
        _dark_edge(d, W_, H_, rad, k)
        x0 = W_ * 0.085
        d.text((x0, H_ * 0.37), '20% Battery', font=_sf(H_ * 0.135, 'Medium'), fill=(255, 255, 255, 255), anchor='lm')
        f2 = _sf(H_ * 0.11)
        d.text((x0, H_ * 0.56), 'Tap to turn on Low Power', font=f2, fill=(72, 72, 76, 255), anchor='lm')
        d.text((x0, H_ * 0.73), 'Mode', font=f2, fill=(72, 72, 76, 255), anchor='lm')
        bw, bh = W_ * 0.14, H_ * 0.25
        bx, by = W_ * 0.73, H_ * 0.5 - bh / 2
        im.alpha_composite(_soft(im.size, 'rounded_rectangle', ([bx - bw * 0.5, by - bh * 0.5, bx + bw * 1.5, by + bh * 1.5], bh * 0.6), (60, 8, 15), 10 * k))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([bx, by, bx + bw, by + bh], radius=bh * 0.3, fill=(80, 5, 16, 255))
        d.rounded_rectangle([bx + bh * 0.1, by + bh * 0.1, bx + bw * 0.32, by + bh * 0.9], radius=bh * 0.18, fill=(200, 10, 40, 255))
        d.rounded_rectangle([bx + bw + bh * 0.04, by + bh * 0.33, bx + bw + bh * 0.14, by + bh * 0.67], radius=bh * 0.05, fill=(80, 5, 16, 255))
    return _ss(fn, w, h)


# ======================================================================
# 手绘小螃蟹贴纸（f16-f23 实测：整体 宽:高 ≈1.4，身体近圆 宽:高 ≈1.15、深红 (190,35,25)，黑描边 3-4px，
# 米黄肚皮 (240,225,130) 占身体下 35%、上沿斜波浪，笑线在红色上；两只大白眼各约 0.17 倍蟹宽，长在暗红眼柄上、黑瞳偏内；
# 连指手套形大钳 + 两节手臂；每侧 3 条分节向下弯的腿）
# ======================================================================

RED, DRED, INK, BELLY = (190, 35, 25, 255), (120, 20, 15, 255), (14, 10, 10, 255), (240, 225, 130, 255)


def _jit(pts, rng, amp):
    return [(x + rng.uniform(-amp, amp), y + rng.uniform(-amp, amp)) for x, y in pts]


def _ell(cx, cy, rx, ry, n=40, a0=0.0, a1=360.0):
    return [(cx + rx * math.cos(math.radians(a)), cy + ry * math.sin(math.radians(a))) for a in np.linspace(a0, a1, n)]


def _crab_pose(W, tilt, claw_l, claw_r, leg_ph, seed):
    """画一张螃蟹姿态（W 是贴纸宽，画在 4 倍尺寸上）：tilt 身体倾角（度），claw_l / claw_r 左右钳抬起量（0-1），leg_ph 腿摆动相位。"""
    k = 4
    H = W / 1.4
    Wk, Hk = int(W * k), int(H * k)
    pad = int(W * 0.08 * k)
    im = Image.new('RGBA', (Wk + 2 * pad, Hk + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(seed)
    u = W * k / 100.0                      # 1 个单位 = 蟹宽 1%
    amp = 0.55 * u                         # 线条手抖幅度
    lw = int(max(3, 2.3 * u))              # 黑描边（贴纸宽 ~170px 时约 3.5px）
    ox, oy = pad, pad
    bcx, bcy = ox + 50 * u, oy + Hk * 0.6  # 身体中心
    brx, bry = 21 * u, 18.5 * u

    def poly(pts, fill, width=lw):
        p = _jit(pts, rng, amp)
        d.polygon(p, fill=fill)
        d.line(p + [p[0]], fill=INK, width=width, joint='curve')

    def limb(pts, wid):
        p = _jit(pts, rng, amp * 0.6)
        d.line(p, fill=INK, width=int(wid + lw * 1.6), joint='curve')
        d.line(p, fill=RED, width=int(wid), joint='curve')
        for q in p[1:-1]:                  # 关节分节线
            d.ellipse([q[0] - lw * 0.5, q[1] - lw * 0.5, q[0] + lw * 0.5, q[1] + lw * 0.5], fill=INK)

    # 腿：每侧 3 条，两节，向外再向下弯
    for side in (-1, 1):
        for j in range(3):
            sw = math.sin(leg_ph + j * 1.7 + (side > 0) * 0.9) * 1.6 * u
            x0, y0 = bcx + side * brx * 0.78, bcy + (2 + j * 5.5) * u
            x1, y1 = x0 + side * (7 + j * 1.0) * u, y0 + (0.5 + j * 0.8) * u + sw
            x2, y2 = x1 + side * (2.5 + j * 0.8) * u, y1 + (6 + j * 0.8) * u - sw * 0.5
            limb([(x0, y0), (x1, y1), (x2, y2)], 2.6 * u)
    # 手臂 + 钳子：短的两节手臂从身体上侧伸出，连指手套形大钳（大掌椭圆 + 拇指椭圆，中间一道 V 形缺口）
    for side, up in ((-1, claw_l), (1, claw_r)):
        sx0, sy0 = bcx + side * brx * 0.88, bcy - 2 * u
        ex, ey = sx0 + side * 9 * u, sy0 - (1 + 4 * up) * u
        hx, hy = ex + side * 4 * u, ey - (3 + 5 * up) * u
        limb([(sx0, sy0), (ex, ey), (hx, hy)], 3.4 * u)
        ang = math.radians(-90 + side * (40 - 25 * up))         # 钳子朝向（0 = 朝右）
        ca, sa = math.cos(ang), math.sin(ang)
        def P(a, b): return (hx + a * ca - b * sa, hy + a * sa + b * ca)
        palm = [P(9 * u + 9 * u * math.cos(t_), -1.2 * u * side + 6.8 * u * math.sin(t_)) for t_ in np.linspace(0, 2 * math.pi, 30)]
        thumb = [P(11 * u + 5.5 * u * math.cos(t_), 5.2 * u * side + 3.2 * u * math.sin(t_)) for t_ in np.linspace(0, 2 * math.pi, 24)]
        pj, tj = _jit(palm, rng, amp * 0.6), _jit(thumb, rng, amp * 0.6)
        for q in (pj, tj): d.line(q + [q[0]], fill=INK, width=int(lw * 2), joint='curve')
        for q in (pj, tj): d.polygon(q, fill=RED)
        d.line(_jit([P(7 * u, 2.6 * u * side), P(17 * u, 2.8 * u * side)], rng, amp * 0.4), fill=INK, width=int(lw * 0.8))
    # 身体：近圆，略带手抖
    bj = _jit(_ell(bcx, bcy, brx, bry, 48), rng, amp)
    d.polygon(bj, fill=RED)
    # 肚皮：身体下 35%，上沿是斜着的正弦波浪线
    bm = Image.new('L', im.size, 0); ImageDraw.Draw(bm).polygon(bj, fill=255)
    belly = Image.new('L', im.size, 0)
    top_y = bcy + bry * 0.3
    wave = [(x, top_y + (x - bcx) * 0.12 + math.sin((x - bcx) / (5.5 * u)) * 1.6 * u) for x in np.linspace(bcx - brx * 1.1, bcx + brx * 1.1, 30)]
    ImageDraw.Draw(belly).polygon(wave + [(bcx + brx * 1.2, bcy + bry * 1.3), (bcx - brx * 1.2, bcy + bry * 1.3)], fill=255)
    bl = Image.fromarray(np.minimum(np.array(bm), np.array(belly)))
    im.paste(Image.new('RGBA', im.size, BELLY), (0, 0), bl)
    d = ImageDraw.Draw(im)
    inner = [p for p in wave if (p[0] - bcx) ** 2 / brx ** 2 + (p[1] - bcy) ** 2 / bry ** 2 < 0.93]
    if len(inner) > 1: d.line(_jit(inner, rng, amp * 0.5), fill=INK, width=int(lw * 0.7), joint='curve')
    d.line(bj + [bj[0]], fill=INK, width=lw, joint='curve')
    # 笑线：红色区域上一条弧
    smile = _ell(bcx + 2 * u, bcy - 2.5 * u, 6 * u, 3.5 * u, 14, 20, 160)
    d.line(_jit(smile, rng, amp * 0.4), fill=INK, width=int(lw * 0.75), joint='curve')
    # 眼柄 + 大白眼（黑瞳偏向内侧）
    for side, ex in ((-1, bcx - 5 * u), (1, bcx + 11 * u)):
        ey = bcy - bry - 13 * u
        stalk = [(bcx + side * 4 * u + 3 * u, bcy - bry * 0.75), (ex, ey + 6 * u)]
        d.line(_jit(stalk, rng, amp * 0.4), fill=INK, width=int(2.2 * u + lw))
        d.line(_jit(stalk, rng, amp * 0.3), fill=DRED, width=int(2.2 * u))
        er = 9.5 * u * (1.0 if side < 0 else 0.9)
        e = _jit(_ell(ex, ey, er * 0.92, er, 30), rng, amp * 0.5)
        d.polygon(e, fill=(255, 255, 255, 255)); d.line(e + [e[0]], fill=INK, width=lw, joint='curve')
        px = ex - side * er * 0.28 if side > 0 else ex + er * 0.05
        pr = er * 0.5
        d.ellipse([px - pr * 0.85, ey - pr + er * 0.08, px + pr * 0.85, ey + pr + er * 0.08], fill=INK)
    im = im.rotate(-tilt, resample=Image.BICUBIC, center=(bcx, bcy))
    return im.resize((int(W + 2 * pad / k), int(H + 2 * pad / k)), Image.LANCZOS)


def crab_poses(W):
    """6 张姿态循环（身体倾角 [-6,-3,0,3,6,3]°，左右钳高度反相，腿交替摆），每张线条抖动的随机种子不同。"""
    tilts = [-6, -3, 0, 3, 6, 3]
    return [_crab_pose(W, t, 0.5 + 0.5 * math.sin(i * math.pi / 3), 0.5 - 0.5 * math.sin(i * math.pi / 3), i * 1.05, 40 + i)
            for i, t in enumerate(tilts)]


# ======================================================================
# 彩色雪花：横向拉丝（条纹长 20-60px、高约 1px、边缘像横向运动模糊），整体偏暗偏紫，f32-f34 实测均值 (86,52,99)（低电量卡）到 (117,103,121)（音乐卡）；
# 水平自相关 10px≈0.7、20px≈0.4，竖向 1px≈0.5、2px≈0
# ======================================================================

SNOW_PAL = np.array([(200, 20, 60), (70, 40, 200), (170, 30, 170), (40, 170, 80), (210, 200, 40), (40, 40, 120), (60, 190, 200), (120, 30, 140)], np.float32)
SNOW_P = [0.15, 0.19, 0.16, 0.15, 0.08, 0.06, 0.1, 0.11]


def snow(w, h, rng, S=1.0):
    rows = max(2, int(h / S) + 1)
    cols = max(2, int(w / (28 * S)) + 3)
    tex = SNOW_PAL[rng.choice(len(SNOW_PAL), size=(rows, cols), p=SNOW_P)]
    tex = tex * rng.uniform(0.7, 1.3, size=(rows, cols, 1)).astype(np.float32)
    ext = w + int(28 * S)
    tex = cv2.resize(tex, (ext, rows), interpolation=cv2.INTER_LINEAR)
    tex = cv2.blur(tex, (max(3, int(21 * S) | 1), 1))
    off = rng.integers(0, max(1, int(28 * S)), size=rows)
    tex = np.stack([tex[y, o:o + w] for y, o in enumerate(off)])
    tex = cv2.resize(tex, (w, h), interpolation=cv2.INTER_NEAREST)
    return (tex * 0.95).clip(0, 255)


# ======================================================================
# A7 轨道
# ======================================================================

# (名字, 画卡时的宽度, 屏幕轨迹 [(原片帧号, 中心 x, 中心 y, 宽度)], 旋转（顺时针为正）, 透视 (左端收, 右端收))
# 轨迹取自拆片笔记 §3.1 逐帧外接框（3:4 画面归一化，已含推镜放大和漂移；出画的那一侧按宽度不变反推中心）：
# 来电 f2 门洞小黑点→f12 长满，之后被推镜带着往左下出画；音乐 f11 右墙→f20；专注 f15→f22；微信 f20→f25；低电量 f23→f30 近似匀速
A7_ITEMS = [
    ('call', .49, [(2, .22, .50, .015), (4, .29, .5075, .14), (6, .275, .515, .245), (8, .265, .52, .37), (10, .26, .52, .44),
                   (12, .255, .525, .49), (14, .235, .525, .49), (20, .225, .54, .49), (24, .175, .545, .49), (30, .155, .56, .49)], -3.0, (0, .035)),
    ('music', .36, [(11, .74, .64, .05), (12, .735, .665, .09), (14, .745, .635, .19), (16, .755, .61, .29), (18, .77, .60, .34),
                    (20, .77, .605, .36), (22, .785, .62, .37), (25, .785, .64, .355), (30, .83, .655, .36)], 5.5, (.05, 0)),
    ('focus', .235, [(15, .665, .415, .07), (16, .665, .41, .11), (18, .695, .40, .15), (20, .695, .395, .21), (22, .69, .39, .24),
                     (30, .71, .395, .26)], 0.0, (0, 0)),
    ('wechat', .29, [(20, .45, .40, .04), (21, .42, .42, .11), (22, .39, .43, .18), (24, .375, .43, .25), (25, .37, .43, .28),
                     (30, .375, .425, .29)], -4.0, (0, 0)),
    ('battery', .49, [(23, .475, .245, .05), (24, .48, .245, .12), (25, .48, .25, .18), (26, .48, .25, .26), (27, .485, .25, .35),
                      (28, .485, .25, .43), (29, .485, .248, .46), (30, .485, .245, .49)], 0.0, (0, 0)),
]
# 小螃蟹中心路径（原片 f0-f30 实测，后段加速）和宽度（f20 实测 172px / 1080 ≈ 16% 画宽，含推镜放大约 1.17 倍）
CRAB_PATH = [(0, (.23, .60)), (10, (.32, .625)), (20, (.42, .65)), (24, (.46, .67)), (28, (.51, .675)), (30, (.57, .68))]
CRAB_W = 0.136


class PhoneUIBurst(Track):
    ORIGIN = 0                                    # 轨道从原片第 0 帧开始（螃蟹 f0 就在门洞露头）

    def __init__(self, spec, env):
        super().__init__(spec, env)
        title, artist = song_parts(env['tpl'], env['plan'])
        name = env['plan'].get('name') or 'ODD'
        hk = env['plan'].get('hook') or {}
        if title == artist or title == name:      # 原声模板拿不到歌名时用原片那首（BGM 就是它），歌手和歌名不能同字
            title, artist = hk.get('song') or '无人乐园', hk.get('artist') or '王俊凯'
        cover = env.get('cover')
        W = self.w
        raw = {'call': ui_call(int(.49 * W), name), 'music': ui_music(int(.36 * W), cover, title, artist),
               'focus': ui_focus(int(.235 * W)), 'wechat': ui_wechat(int(.29 * W)), 'battery': ui_battery(int(.49 * W))}
        self.ui = {n: _taper(raw[n], *tp) for n, _, _, _, tp in A7_ITEMS}
        self.crab = crab_poses(CRAB_W * W)
        self.last, self.prev_s, self.sharp = {}, {}, {}

    def _card(self, name, s):
        """按缩放比取卡片；低电量卡本帧比上一帧放大超过 8% 时加运动模糊（f24-f30 快速长大时文字边缘晕开约 3px，其余卡原片是清晰的）。"""
        img = self.ui[name]
        im = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.LANCZOS)
        ps = self.prev_s.get(name)
        self.sharp[name] = im
        if name == 'battery' and ps and s / ps > 1.03:
            im = im.filter(ImageFilter.GaussianBlur(min(3.0 * self.S, self.S * (0.8 + 12 * (s / ps - 1)))))
        self.prev_s[name] = s
        return im

    def draw(self, ctx, rel, k, t, top, behind):
        f = self.f_of(t)
        if rel == 0:
            sc = _mat_scale(ctx, k)
            cards = Image.new('RGBA', top.size, (0, 0, 0, 0))
            for name, wref, keys, ang, _ in A7_ITEMS:
                if f < keys[0][0] - 0.5: continue
                x, y, wd = interp_track([(q[0], q[1:]) for q in keys], f)
                pos = (x * self.w, y * self.h)
                im = self._card(name, wd / wref)
                paste(cards, im, pos, ang)
                self.last[name] = (pos, ang, self.sharp[name])     # 雪花段用没加运动模糊的那张（f31 白字是清晰的）
            # 灰色人形（C4，转场里记在 ctx.sil_layer）在卡片之上、螃蟹之下：底片里已经有人形，这里只在卡片覆盖处再盖一次
            sil = getattr(ctx, 'sil_layer', {}).get(k)
            if sil is not None and cards.getbbox():
                (x0, y0, x1, y1), rgb, a = sil
                ca = np.array(cards)
                sub = ca[y0:y1, x0:x1].astype(np.float32)
                aa = (a * sub[..., 3] / 255)[..., None]
                sub[..., :3] = sub[..., :3] * (1 - aa) + rgb.astype(np.float32) * aa
                ca[y0:y1, x0:x1] = sub.clip(0, 255).astype(np.uint8)
                cards = Image.fromarray(ca, 'RGBA')
            top.alpha_composite(cards)
            # 小螃蟹：每 2 帧换一张姿态；f0-f8 左边被门框挡住（f0 只露一点红、f4 露出眼睛和半个身子、f8 全出来）
            cx, cy = interp_track(CRAB_PATH, f)
            cr = self.crab[int(f // 2) % len(self.crab)]
            if f < 8:
                a = np.array(cr)
                a[:, :int(cr.width * interp_track([(0, .78), (2, .6), (4, .4), (6, .2), (8, 0.0)], f)), 3] = 0
                cr = Image.fromarray(a, 'RGBA')
            paste(top, cr, (cx * self.w, cy * self.h), 0, sx=sc, sy=sc)
        elif rel == 1 and k < 7:
            # 切镜后面板原位留在新画面上碎成雪花（f31-f37）：
            # f31 白字白图标保持清晰、卡底换雪花；f32-f35 全雪花、文字约 30% 透出、面板往左下漂；
            # f36 雪花提亮成一次白闪；f37 只剩稀疏横线约 35%；f38 消失
            rng = np.random.default_rng(100 + k)
            for name, (pos, ang, im) in self.last.items():
                # 先把卡片转到屏幕上的角度再填雪花：原片的拉丝是屏幕水平的，不跟着卡片倾斜
                a = np.array(_rot(im, ang)).astype(np.float32)
                hh, ww = a.shape[:2]
                sn = snow(ww, hh, rng, self.S)
                if k >= 4:                       # 面板左右两端 8% 宽度里雪花变成竖向拉丝
                    vs = snow(hh, ww, rng, self.S).transpose(1, 0, 2)
                    e = max(1, int(ww * 0.08))
                    sn[:, :e] = vs[:, :e]; sn[:, -e:] = vs[:, -e:]
                # 白字白图标（最暗通道也亮）整留，红绿按钮这类彩色亮块留六成
                tm = np.maximum(np.clip((a[..., :3].min(axis=2) - 140) / 40, 0, 1), 0.6 * np.clip((a[..., :3].max(axis=2) - 140) / 40, 0, 1))[..., None]
                al = a[..., 3]
                if k == 0:
                    rgb = sn * (1 - tm) + a[..., :3] * tm
                elif k <= 4:
                    rgb = sn * (1 - 0.3 * tm) + a[..., :3] * 0.3 * tm
                elif k == 5:                     # 白闪：原片 f36 均值 (190,185,187)，拉丝的明暗对比还在
                    rgb = sn * 0.9 + np.array((95, 105, 85), np.float32)
                else:
                    rgb = sn * 1.15
                    al = al * 0.35 * (rng.random(hh) < 0.25)[:, None]
                out = Image.fromarray(np.dstack([rgb.clip(0, 255), al]).astype(np.uint8), 'RGBA')
                p = (pos[0] - 0.012 * k * self.w, pos[1] + 0.006 * k * self.h) if k else pos
                paste(top, out, p)

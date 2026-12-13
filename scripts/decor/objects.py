"""D1 杯子、瓶子、产品 → 拟人包装（手法库 D 类第 1 条）。

原片出处（都按原片逐帧放大测量，尺寸一律折算成「占物体宽度的比例」，不写原片坐标）：
  甜啦啦 2.13-3.10  冰淇淋泰奶：哭脸 + 白点引线胶囊名字标签，四角贴合杯身              → cry
  甜啦啦 4.97-5.63  甜筒：右上 3 根黄橙楔形强调线，逐帧抖动                              → burst
  甜啦啦 6.80-8.13  两杯：红茶杯盖撕边纸条；泰奶生气脸 + 💢 + S 形小手臂 + 左手挂价签     → angry（两杯时第二杯配撕边纸条）
  甜啦啦 10.67-12.23 茉莉初露瓶：颜文字脸（睫毛眼、ω 嘴、腮红）+ 两只挥动的小手          → kawaii
  甜啦啦 14.43-15.67 柠檬茶：XD 大笑脸（白边黑线、粉嘴、腮红），随杯身转                  → xd
  甜啦啦 17.27-18.20 滚动的蓝气球：白眼 + 问号，整张脸跟着物体刚性转                     → wow
  旷野 3.60-4.38   两个杯盖上各坐一个戴耳机的 Q 版小人，配跳动声波 / 五线谱音符           → listen
  moment 3.43-4.20 杯盖上挥钳小螃蟹；咖啡杯沿倒挂条纹衫小人、身下滴水                    → crab / rim
  一年秋 4.43-5.70 联名小人趴杯沿、头顶思考泡泡                                         → rim（带思考泡泡）
  第一批 07 6.07   咖啡杯盖上方放射强调线                                                → burst

镜头里怎么挑（spec.variant 指定 > 模板 note 里的关键词 > 按物体和镜头自动挑）：
  有壶/碗正往杯里倒东西 → rim（倒挂小人被淋得滴水）
  瓶子：躺倒、滚动 → wow；立着 → kawaii
  气球 → wow；甜筒/冰淇淋 → burst
  两个杯子并排 → angry + 撕边纸条（甜啦啦第 8 镜那种双杯摆拍）
  一个杯子朝镜头靠近（被递过来）→ cry + 名字标签；被手拿着 → xd；放着不动 → kawaii + 名字标签
找不到杯瓶时不画，日志说明。

几何：物体用 SAM2 逐帧抠轮廓，每帧从蒙版求「杯口中心、朝上方向、杯口宽、杯身宽、重心」并做时间平滑；
贴在杯身上的东西（脸、纸条）按杯口宽缩放、按朝上方向旋转、横向按圆柱面压缩（四角贴合），再按物体蒙版裁掉被手指挡住的部分；
挂在杯外的东西（手臂、价签、小人、标签、强调线）跟着同一套几何走，不裁。
"""
import json, math, os, subprocess
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from common import FPS, find_font
import props
import perceive
import layers
from openers.base import Track, paste
from layers import detect_frames as _detect, frames_key as _fkey, CACHE_DIR as CACHE

INK = (16, 16, 16, 255)
WHITE = (255, 255, 255, 255)

CUPS = ['cup', 'mug', 'coffee cup', 'glass', 'plastic cup', 'milk tea cup', 'drink cup', 'paper cup', 'can']
BOTTLES = ['bottle', 'plastic bottle', 'jar']
OTHERS = ['ice cream', 'ice cream cone', 'balloon']
POURERS = ['pitcher', 'jug', 'teapot', 'kettle', 'bowl']
VOCAB = CUPS + BOTTLES + OTHERS + POURERS + ['hand', 'person']
ZH = {'cup': '杯子', 'mug': '马克杯', 'coffee cup': '咖啡杯', 'glass': '玻璃杯', 'plastic cup': '塑料杯', 'milk tea cup': '奶茶杯',
      'drink cup': '饮料杯', 'paper cup': '纸杯', 'can': '易拉罐', 'bottle': '瓶子', 'plastic bottle': '塑料瓶', 'jar': '罐子',
      'ice cream': '冰淇淋', 'ice cream cone': '甜筒', 'balloon': '气球', 'pitcher': '壶', 'jug': '壶', 'teapot': '茶壶',
      'kettle': '水壶', 'bowl': '茶碗'}
# 素材描述里的关键词 → 名字标签上写什么（计划里 spec.name 优先）
DRINK_WORDS = [('抹茶', '抹茶拿铁'), ('拿铁', '拿铁'), ('奶茶', '奶茶'), ('咖啡', '咖啡'), ('果汁', '果汁'), ('可乐', '可乐'),
               ('啤酒', '啤酒'), ('柠檬', '柠檬茶'), ('茶', '茶'), ('塑料瓶', '塑料瓶'), ('瓶子', '塑料瓶'), ('瓶', '瓶子')]
# 模板 note 关键词 → 变体（原片在这一刻用的是哪一种）
NOTE_WORDS = [('耳机', 'listen'), ('螃蟹', 'crab'), ('倒挂', 'rim'), ('趴杯沿', 'rim'), ('攀杯', 'rim'), ('哭脸', 'cry'),
              ('生气', 'angry'), ('颜文字', 'kawaii'), ('XD', 'xd'), ('笑脸', 'xd'), ('问号', 'wow'), ('气球', 'wow'),
              ('强调', 'burst'), ('撕边', 'angry'), ('胶囊', 'cry')]
VARIANTS = {'cry', 'angry', 'kawaii', 'xd', 'wow', 'listen', 'crab', 'rim', 'burst', 'label', 'strip'}


# ======================================================================
# 画图小工具：3 倍超采样、圆头线、贝塞尔
# ======================================================================

def _ss(fn, w, h, k=3):
    im = Image.new('RGBA', (max(1, int(w * k)), max(1, int(h * k))), (0, 0, 0, 0))
    fn(ImageDraw.Draw(im), im, k)
    return im.resize((max(1, int(w)), max(1, int(h))), Image.LANCZOS)


def _line(d, pts, wd, col=INK):
    """圆头圆角折线（手绘笔感）：折线 + 每个顶点盖一个圆。"""
    pts = [(float(x), float(y)) for x, y in pts]
    if len(pts) > 1: d.line(pts, fill=col, width=max(1, int(round(wd))), joint='curve')
    r = wd / 2
    for x, y in (pts[0], pts[-1]): d.ellipse([x - r, y - r, x + r, y + r], fill=col)


def _bez(p0, p1, p2, p3, n=28):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = map(np.array, (p0, p1, p2, p3))
    return list(map(tuple, (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3))


def _ell(d, cx, cy, rx, ry, **kw): d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], **kw)


def _font(size, weight='medium'):
    idx = {'regular': 3, 'medium': 7, 'bold': 11}[weight]
    try: return ImageFont.truetype(find_font('PingFang.ttc'), max(6, int(size)), index=idx)
    except Exception: return ImageFont.truetype(find_font(*props.SANS), max(6, int(size)))


def _outlined(img, ow, col=WHITE):
    """贴纸白边：按 alpha 往外扩 ow 像素，铺一层白色垫在下面。"""
    if ow < 0.6: return img
    p = int(math.ceil(ow)) + 2
    big = Image.new('RGBA', (img.width + 2 * p, img.height + 2 * p), (0, 0, 0, 0)); big.alpha_composite(img, (p, p))
    a = np.array(big.split()[3])
    r = int(round(ow))
    m = cv2.dilate((a > 40).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    m = cv2.GaussianBlur(m, (0, 0), 0.6)
    base = Image.new('RGBA', big.size, col); base.putalpha(Image.fromarray(m))
    base.alpha_composite(big)
    return base


def _soft(img, s):
    """原片贴纸随视频压缩略发软：极轻的模糊（s = 画宽/1080）。"""
    return img.filter(ImageFilter.GaussianBlur(0.45 * s)) if s > 0.3 else img


def _cyl(img, ratio):
    """把平面贴图包到圆柱面上：贴图宽占柱子直径的 ratio，越靠两边越被压窄（杯身透视）。"""
    if ratio < 0.25: return img
    a = np.array(img)
    h, w = a.shape[:2]
    R = w / 2 / min(0.98, ratio)                     # 柱子半径（贴图像素）
    half = R * math.sin(w / 2 / R)
    W2 = int(math.ceil(2 * half)) + 2
    xs = np.arange(W2) - W2 / 2                       # 屏幕上的横坐标
    src = R * np.arcsin(np.clip(xs / R, -1, 1)) + w / 2
    mx = np.tile(src.astype(np.float32), (h, 1)); my = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, W2))
    out = cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return Image.fromarray(out, 'RGBA')


# ======================================================================
# 拟人脸：e = 单只眼宽（像素），贴图中心 = 两眼连线中点往下一点
# ======================================================================

def face_cry(e, lw_min=0.0):
    """哭脸（甜啦啦 f64-f92 放大）：竖椭圆黑眼 + 两块白高光（斜长条 + 小椭圆），眼底一汪浅蓝泪（深蓝细边、白色反光），
    两眼上方一条连着的波浪眉（中间一个小尖），两眼间偏下一小段下弯嘴。黑线粗约眼宽 11%，不细于 lw_min 像素。"""
    W, H = 4.0 * e, 3.2 * e
    def fn(d, im, k):
        E = e * k; cx, cy = W * k / 2, H * k * 0.46
        lw = max(0.11 * E, lw_min * k)
        # 波浪眉：左右两段向下弯的弧在中间相交成一个小尖
        # 两段往下坠的弧在中间相交成一个小尖（「︶^︶」），右端略高
        def yb(t):
            x = 2 * t - 1
            return cy - 0.86 * E + 0.13 * E * math.sin(math.pi * abs(x)) - 0.06 * E * x + 0.05 * E * abs(x) ** 2
        pts = [(cx - 1.55 * E + 3.1 * E * t, yb(t)) for t in np.linspace(0, 1, 60)]
        _line(d, pts, lw)
        for sx in (-1, 1):
            ex = cx + sx * 0.88 * E
            _ell(d, ex, cy, 0.5 * E, 0.55 * E, fill=INK)
            # 泪：杯底一汪，压住眼睛下沿 1/4
            ty = cy + 0.48 * E
            d.chord([ex - 0.56 * E, ty - 0.28 * E, ex + 0.56 * E, ty + 0.30 * E], 0, 360, fill=(40, 130, 175, 255))
            d.chord([ex - 0.53 * E, ty - 0.25 * E, ex + 0.53 * E, ty + 0.27 * E], 0, 360, fill=(92, 200, 226, 255))
            _line(d, [(ex - 0.32 * E, ty + 0.02 * E), (ex - 0.08 * E, ty - 0.06 * E)], 0.09 * E, (225, 248, 252, 255))
            # 眼高光：左上一条斜长条 + 下面一个小椭圆
            hl = Image.new('RGBA', im.size, (0, 0, 0, 0)); hd = ImageDraw.Draw(hl)
            _ell(hd, ex - 0.12 * E, cy - 0.24 * E, 0.22 * E, 0.085 * E, fill=WHITE)
            hl = hl.rotate(12, center=(ex - 0.12 * E, cy - 0.24 * E), resample=Image.BICUBIC)
            im.alpha_composite(hl)
            _ell(d, ex - 0.1 * E, cy - 0.04 * E, 0.09 * E, 0.065 * E, fill=WHITE)
        d.arc([cx - 0.22 * E, cy + 0.95 * E, cx + 0.32 * E, cy + 1.35 * E], 195, 335, fill=INK, width=int(max(0.1 * E, lw_min * k)))
    return _ss(fn, W, H)


def face_angry(D):
    """生气脸（甜啦啦 f211-f243）：圆黑眼（右下大白点 + 左上小白点），上方一对粗黑 V 字怒眉，眼下中间一个小「^」嘴。D = 眼直径。"""
    W, H = 3.0 * D, 2.3 * D
    def fn(d, im, k):
        E = D * k; cx, cy = W * k / 2, H * k * 0.55
        for sx in (-1, 1):
            ex = cx + sx * 0.78 * E
            _ell(d, ex, cy, 0.5 * E, 0.5 * E, fill=INK)
            _ell(d, ex + 0.13 * E, cy + 0.12 * E, 0.19 * E, 0.19 * E, fill=WHITE)
            _ell(d, ex - 0.2 * E, cy - 0.2 * E, 0.09 * E, 0.09 * E, fill=WHITE)
            # 怒眉：外高内低，内端压到眼睛上沿
            _line(d, [(ex + sx * 0.5 * E, cy - 0.85 * E), (ex - sx * 0.42 * E, cy - 0.45 * E)], 0.17 * E)
        _line(d, [(cx - 0.13 * E, cy + 0.55 * E), (cx, cy + 0.42 * E), (cx + 0.13 * E, cy + 0.55 * E)], 0.07 * E)
    return _ss(fn, W, H)


def face_kawaii(e, alpha=1.0, lw_min=0.0):
    """颜文字脸（甜啦啦 f341-f366）：带三根睫毛的竖椭圆黑眼（右上白高光）、眼上方各一小撇眉、粗「ω」嘴、两颊半透明粉腮红。e = 眼宽。
    原片五官是实心黑粗线：睫毛约眼宽 11%、眉 14%、ω 嘴 19%，都不细于 lw_min 像素（浅色杯面上也要一眼看清）。"""
    W, H = 4.4 * e, 3.0 * e
    def fn(d, im, k):
        E = e * k; cx, cy = W * k / 2, H * k * 0.38
        L = lambda r, m=1.0: max(r * E, m * lw_min * k)
        blush = Image.new('RGBA', im.size, (0, 0, 0, 0)); bd = ImageDraw.Draw(blush)
        for sx in (-1, 1):
            _ell(bd, cx + sx * 1.45 * E, cy + 0.85 * E, 0.72 * E, 0.32 * E, fill=(240, 150, 170, 175))
        im.alpha_composite(blush.filter(ImageFilter.GaussianBlur(0.04 * E)))
        for sx in (-1, 1):
            ex = cx + sx * 1.05 * E
            _ell(d, ex, cy, 0.5 * E, 0.56 * E, fill=INK)
            _ell(d, ex + 0.16 * E, cy - 0.16 * E, 0.15 * E, 0.15 * E, fill=WHITE)
            _ell(d, ex - 0.18 * E, cy + 0.2 * E, 0.07 * E, 0.07 * E, fill=WHITE)
            for j, a in enumerate((-35, -10, 15)):       # 睫毛在眼睛外上角
                r = math.radians(a + (0 if sx > 0 else 180)) if sx > 0 else math.radians(180 - a)
                bx, by = ex + sx * 0.38 * E, cy - 0.38 * E + j * 0.12 * E
                _line(d, [(bx, by), (bx + math.cos(r) * 0.28 * E * (1 if sx > 0 else 1), by - 0.22 * E + j * 0.05 * E)], L(0.11))
            _line(d, [(ex - 0.2 * E * sx, cy - 0.98 * E), (ex + 0.2 * E * sx, cy - 0.87 * E)], L(0.14))
        # ω 嘴：两个连着的 U
        my = cy + 0.85 * E
        pts = [(cx - 0.62 * E + 1.24 * E * t, my + 0.32 * E * abs(math.sin(2 * math.pi * t))) for t in np.linspace(0, 1, 50)]
        _line(d, pts, L(0.19, 1.3))
    im = _ss(fn, W, H)
    if alpha < 1:
        a = im.split()[3].point(lambda v: int(v * alpha)); im.putalpha(a)
    return im


def face_xd(F, lw_min=0.0):
    """XD 大笑脸（甜啦啦 f433-f469）：两只「眯成一条缝」的眼（斜横线 + 中间竖起一笔，像「⊥」），眼上方两撇笑出来的短线，
    张开的粉色大嘴（黑边），两颊粉腮红；所有黑线外面一圈白边（约黑线粗的 0.45 倍）。F = 整张脸宽。"""
    W, H = F, 0.8 * F
    def fn(d, im, k):
        U = F * k; cx, cy = W * k / 2, H * k * 0.42
        lw = max(0.045 * U, lw_min * k); ow = 0.4 * lw
        strokes = []
        for sx in (-1, 1):
            ex = cx + sx * 0.25 * U
            strokes.append([(ex - 0.11 * U, cy + 0.03 * U * sx), (ex + 0.11 * U, cy - 0.03 * U * sx)])
            strokes.append([(ex, cy), (ex - 0.005 * U * sx, cy - 0.11 * U)])
            strokes.append([(ex - 0.03 * U * sx + sx * 0.06 * U, cy - 0.2 * U), (ex + sx * 0.1 * U, cy - 0.26 * U)])
            strokes.append([(ex - sx * 0.06 * U, cy - 0.21 * U), (ex - sx * 0.03 * U, cy - 0.28 * U)])
        for sx in (-1, 1):
            bx, by = cx + sx * 0.38 * U, cy + 0.13 * U
            _ell(d, bx, by, 0.095 * U + ow, 0.055 * U + ow, fill=WHITE)
            _ell(d, bx, by, 0.095 * U, 0.055 * U, fill=(236, 150, 165, 255))
        for s in strokes: _line(d, s, lw + 2 * ow, WHITE)
        for s in strokes: _line(d, s, lw, INK)
        mx, my = cx + 0.02 * U, cy + 0.22 * U
        _ell(d, mx, my, 0.15 * U + ow + lw / 2, 0.13 * U + ow + lw / 2, fill=WHITE)
        _ell(d, mx, my, 0.15 * U + lw / 2, 0.13 * U + lw / 2, fill=INK)
        _ell(d, mx, my, 0.15 * U - lw / 2, 0.13 * U - lw / 2, fill=(238, 160, 172, 255))
    return _ss(fn, W, H)


def face_wow(e, mouth=0):
    """问号脸（甜啦啦 f518-f546 蓝气球）：两只白色竖椭圆眼（黑边、黑瞳孔点），眼睛左侧两道短汗线，眼下一小段嘴
    （mouth=0 一字嘴 / 1 小 o 嘴，4-6 帧一换），右上一个小黑问号。e = 眼宽。"""
    W, H = 4.6 * e, 3.2 * e
    def fn(d, im, k):
        E = e * k; cx, cy = W * k * 0.48, H * k * 0.55
        for sx in (-1, 1):
            ex = cx + sx * 0.62 * E
            _ell(d, ex, cy, 0.5 * E, 0.68 * E, fill=WHITE, outline=INK, width=int(0.09 * E))
            _ell(d, ex + 0.1 * E, cy + 0.05 * E, 0.15 * E, 0.15 * E, fill=INK)
        for j in range(2):
            _line(d, [(cx - 1.55 * E, cy - 0.5 * E + j * 0.35 * E), (cx - 1.3 * E, cy - 0.62 * E + j * 0.35 * E)], 0.08 * E)
        if mouth: _ell(d, cx + 0.05 * E, cy + 1.0 * E, 0.13 * E, 0.13 * E, outline=INK, width=int(0.08 * E))
        else: _line(d, [(cx - 0.12 * E, cy + 1.0 * E), (cx + 0.2 * E, cy + 0.98 * E)], 0.08 * E)
        f = _font(1.0 * E, 'bold')
        d.text((cx + 1.35 * E, cy - 1.2 * E), '?', font=f, fill=INK, anchor='mm')
    return _ss(fn, W, H)


# ======================================================================
# 名字类：白点引线胶囊标签、撕边纸条、价签
# ======================================================================

def capsule(text, th, side=1):
    """白点引线胶囊（甜啦啦 f64-f92）：白色圆角胶囊（圆角 = 半高、无描边、极淡投影），黑色中粗黑体字高 th；
    左边一根深灰细线（约 2px）横着连到一个带柔光的白圆点（直径约 0.6 字高）。side=-1 时胶囊在圆点左边。
    返回 (贴图, 圆点在贴图里的位置)。"""
    tw = _font(th * 1.05, 'medium').getlength(text)
    ch = th * 1.75; cw = tw + 1.5 * th
    lead, dot = 1.55 * th, 0.62 * th
    pad = 0.5 * th
    W, H = cw + lead + dot + 2 * pad, ch + 2 * pad
    def fn(d, im, k):
        K = k
        dx = pad + dot / 2 if side > 0 else W - pad - dot / 2
        cy = H / 2
        x0 = pad + dot + lead if side > 0 else pad
        sh = Image.new('RGBA', im.size, (0, 0, 0, 0)); sd = ImageDraw.Draw(sh)
        sd.rounded_rectangle([x0 * K, (cy - ch / 2 + 0.06 * th) * K, (x0 + cw) * K, (cy + ch / 2 + 0.1 * th) * K], radius=ch / 2 * K, fill=(0, 0, 0, 40))
        im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(0.15 * th * K)))
        d.rounded_rectangle([x0 * K, (cy - ch / 2) * K, (x0 + cw) * K, (cy + ch / 2) * K], radius=ch / 2 * K, fill=(252, 252, 252, 255))
        d.text(((x0 + cw / 2) * K, cy * K), text, font=_font(th * 1.05 * K, 'medium'), fill=(20, 20, 20, 255), anchor='mm')
        lx0, lx1 = (dx + dot / 2, x0) if side > 0 else (x0 + cw, dx - dot / 2)
        d.line([(lx0 * K, cy * K), (lx1 * K, cy * K)], fill=(55, 55, 55, 230), width=max(1, int(0.07 * th * K)))
        glow = Image.new('RGBA', im.size, (0, 0, 0, 0)); gd = ImageDraw.Draw(glow)
        _ell(gd, dx * K, cy * K, dot * 0.75 * K, dot * 0.75 * K, fill=(255, 255, 255, 150))
        im.alpha_composite(glow.filter(ImageFilter.GaussianBlur(0.2 * th * K)))
        _ell(d, dx * K, cy * K, dot / 2 * K, dot / 2 * K, fill=(250, 250, 250, 255))
        _ell(d, dx * K, cy * K, dot / 4 * K, dot / 4 * K, fill=(222, 222, 222, 255))
    img = _ss(fn, W, H)
    return img, ((pad + dot / 2) if side > 0 else (W - pad - dot / 2), H / 2)


def torn_strip(text, Wd, seed=3):
    """撕边纸条（甜啦啦 f204-f243）：白纸条宽高比约 3.5:1，左右两端不规则锯齿撕边，黑色中粗黑体字高约条高 0.5，
    下沿一层很淡的投影。贴图不含倾斜，倾斜由调用方加。"""
    rng = np.random.default_rng(seed)
    Hd = Wd / 3.4
    th = 0.5 * Hd
    # 字太长就把纸条拉长
    tw = _font(th, 'medium').getlength(text)
    Wd = max(Wd, tw + 0.9 * Hd)
    teeth = 7
    lx = [0.03 * Wd * (1 + (i % 2) * 1.4 + rng.uniform(-0.4, 0.4)) for i in range(teeth + 1)]
    rx = [Wd - 0.03 * Wd * (1 + ((i + 1) % 2) * 1.4 + rng.uniform(-0.4, 0.4)) for i in range(teeth + 1)]
    pad = 0.12 * Hd
    def fn(d, im, k):
        ys = [pad + Hd * i / teeth for i in range(teeth + 1)]
        poly = [(pad + x, y) for x, y in zip(lx, ys)] + [(pad + x, y) for x, y in zip(rx[::-1], ys[::-1])]
        sh = Image.new('RGBA', im.size, (0, 0, 0, 0)); ImageDraw.Draw(sh).polygon([(x * k, (y + 0.05 * Hd) * k) for x, y in poly], fill=(0, 0, 0, 55))
        im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(0.06 * Hd * k)))
        d.polygon([(x * k, y * k) for x, y in poly], fill=(250, 250, 248, 255))
        d.text(((pad + Wd / 2) * k, (pad + Hd / 2) * k), text, font=_font(th * k, 'medium'), fill=(18, 18, 18, 255), anchor='mm')
    return _ss(fn, Wd + 2 * pad, Hd + 2 * pad)


def price_tag(text, tw_):
    """价签（甜啦啦 f211-f243）：白色竖条吊牌，上端削成尖角、开一个小圆孔，竖排黑色粗黑体字（字高约牌宽 0.62），
    细灰边 + 淡投影。tw_ = 牌宽，高按字数定（5 个字时约 2.45 倍牌宽）。返回 (贴图, 孔在贴图里的位置)。"""
    n = max(2, len(text))
    th = 0.62 * tw_
    Ht = 0.42 * tw_ + n * th * 1.02 + 0.25 * tw_
    pad = 0.15 * tw_
    def fn(d, im, k):
        x0, y0, x1, y1 = pad, pad, pad + tw_, pad + Ht
        poly = [((x0 + x1) / 2, y0), (x1, y0 + 0.3 * tw_), (x1, y1), (x0, y1), (x0, y0 + 0.3 * tw_)]
        sh = Image.new('RGBA', im.size, (0, 0, 0, 0)); ImageDraw.Draw(sh).polygon([((x + 0.04 * tw_) * k, (y + 0.05 * tw_) * k) for x, y in poly], fill=(0, 0, 0, 60))
        im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(0.06 * tw_ * k)))
        d.polygon([(x * k, y * k) for x, y in poly], fill=(250, 250, 250, 255), outline=(170, 170, 170, 255))
        _ell(d, (x0 + x1) / 2 * k, (y0 + 0.24 * tw_) * k, 0.07 * tw_ * k, 0.07 * tw_ * k, fill=(70, 70, 70, 255))
        f = _font(th * k, 'bold')
        for i, ch in enumerate(text):
            d.text(((x0 + x1) / 2 * k, (y0 + 0.42 * tw_ + th * 1.02 * (i + 0.5)) * k), ch, font=f, fill=(15, 15, 15, 255), anchor='mm')
    return _ss(fn, tw_ + 2 * pad, Ht + 2 * pad), (pad + tw_ / 2, pad + 0.24 * tw_)


# ======================================================================
# 小人：戴耳机 Q 版坐姿小人（旷野）、倒挂条纹衫小人（moment）、声波 / 音符 / 思考泡泡
# 都按「宽 100 单位」的坐标画，黑描边约 2% 宽，外面一圈白贴纸边
# ======================================================================

SKIN = (252, 222, 204, 255)
DENIM = (78, 108, 152, 255)


def chibi_listener(Wp, girl=False, pose=0):
    """戴耳机的 Q 版小人坐在杯口（旷野 f108-f131）：二头身大头（头宽约全身宽 70%）、圆脸点点眼、粉腮红、灰色头戴耳机，
    牛仔外套白 T，男孩黑短发 + 深色短裤，女孩黑色长卷发 + 碎花裙；两条短腿垂在杯身前，白袜白鞋。
    pose 0/1 是头轻微左右歪的两张。返回 (贴图, 屁股坐点在贴图里的位置)。"""
    Hp = 1.32 * Wp
    pad = 0.06 * Wp
    def fn(d, im, k):
        u = Wp * k / 100; ox, oy = pad * k, pad * k
        P = lambda x, y: (ox + x * u, oy + y * u)
        lw = 1.9 * u
        tilt = -3 if pose else 3
        # 腿和鞋（最下层）：大腿被透视压短，小腿垂下
        for sx in (-1, 1):
            x = 50 + sx * 9
            d.rounded_rectangle([*P(x - 5.5, 92), *P(x + 5.5, 116)], radius=5 * u, fill=SKIN, outline=INK, width=int(lw))
            d.rectangle([*P(x - 5.5 + 0.9, 109), *P(x + 5.5 - 0.9, 117)], fill=WHITE)
            d.line([P(x - 5.5, 109), P(x + 5.5, 109)], fill=INK, width=int(lw * 0.7))
            _ell(d, *P(x + sx * 1.5, 121), 8.5 * u, 5.5 * u, fill=(236, 236, 236, 255), outline=INK, width=int(lw))
            d.line([P(x - 6 + sx * 1.5, 123), P(x + 7 + sx * 1.5, 123)], fill=(120, 60, 70, 255), width=int(lw * 0.9))
        if girl:
            sk = [P(27, 80), P(73, 80), P(80, 101), P(20, 101)]
            d.polygon(sk, fill=(250, 238, 222, 255))
            d.line(sk + [sk[0]], fill=INK, width=int(lw))
            rng = np.random.default_rng(5)
            for _ in range(18):
                fx, fy = rng.uniform(26, 74), rng.uniform(83, 99)
                col = [(232, 120, 120, 255), (240, 190, 80, 255), (120, 160, 220, 255), (150, 190, 120, 255)][rng.integers(4)]
                _ell(d, *P(fx, fy), 2.3 * u, 2.3 * u, fill=col)
        else:
            d.rounded_rectangle([*P(33, 82), *P(67, 97)], radius=3 * u, fill=(48, 48, 58, 255), outline=INK, width=int(lw))
        # 上身：牛仔外套 + 白 T，两手撑在杯沿
        body = [P(31, 58), P(69, 58), P(73, 86), P(27, 86)]
        d.polygon(body, fill=DENIM); d.line(body + [body[0]], fill=INK, width=int(lw))
        d.polygon([P(44, 58), P(56, 58), P(55, 85), P(45, 85)], fill=WHITE)
        d.line([P(44, 58), P(45, 85)], fill=INK, width=int(lw * 0.8)); d.line([P(56, 58), P(55, 85)], fill=INK, width=int(lw * 0.8))
        for sx in (-1, 1):
            arm = [P(50 + sx * 18, 61), P(50 + sx * 25, 76), P(50 + sx * 26, 87)]
            _line(d, arm, 8 * u, INK); _line(d, arm, 8 * u - 2 * lw, DENIM)
            _ell(d, *P(50 + sx * 26, 90), 4.5 * u, 4 * u, fill=SKIN, outline=INK, width=int(lw * 0.8))
        # 大头
        hx, hy = 50 + tilt, 32
        hair = (22, 20, 22, 255)
        if girl:                                        # 长卷发垫在头后面，两侧波浪垂到腰
            for sx in (-1, 1):
                pts = [P(hx + sx * (30 + 3.5 * math.sin(i * 1.3)), hy - 6 + i * 6.5) for i in range(9)]
                pts += [P(hx + sx * (16 + 2 * math.sin(i)), hy + 46 - i * 6.5) for i in range(9)]
                d.polygon(pts, fill=hair)
            _ell(d, *P(hx, hy - 3), 33 * u, 30 * u, fill=hair)
        _ell(d, *P(hx, hy + 2), 28 * u, 25 * u, fill=SKIN, outline=INK, width=int(lw))
        if girl:
            d.chord([*P(hx - 29, hy - 27), *P(hx + 29, hy + 9)], 180, 360, fill=hair)
            for j in range(4):
                x = hx - 14 + j * 9
                d.pieslice([*P(x - 6, hy - 10), *P(x + 6, hy + 2)], 0, 180, fill=hair)
        else:
            d.chord([*P(hx - 30, hy - 30), *P(hx + 30, hy + 12)], 172, 368, fill=hair)
            for j in range(6):
                x = hx - 22 + j * 8.5
                d.polygon([P(x - 4.5, hy - 10), P(x + 1.5, hy + 0), P(x + 5, hy - 10)], fill=hair)
        # 耳机
        d.arc([*P(hx - 31, hy - 32), *P(hx + 31, hy + 26)], 188, 352, fill=INK, width=int(5 * u))
        d.arc([*P(hx - 31, hy - 32), *P(hx + 31, hy + 26)], 190, 350, fill=(150, 150, 156, 255), width=int(2.6 * u))
        for sx in (-1, 1):
            d.rounded_rectangle([*P(hx + sx * 29 - 6.5, hy - 4), *P(hx + sx * 29 + 6.5, hy + 15)], radius=5 * u,
                                fill=(140, 140, 146, 255), outline=INK, width=int(lw))
            d.rounded_rectangle([*P(hx + sx * 29 - 3, hy - 1), *P(hx + sx * 29 + 3, hy + 12)], radius=3 * u, fill=(185, 185, 190, 255))
        for sx in (-1, 1):
            _ell(d, *P(hx + sx * 9, hy + 7), 2.6 * u, 3.0 * u, fill=INK)
            _ell(d, *P(hx + sx * 16, hy + 13), 5 * u, 3 * u, fill=(246, 168, 168, 255))
        d.arc([*P(hx - 3.5, hy + 10), *P(hx + 3.5, hy + 16)], 20, 160, fill=INK, width=int(lw * 0.8))
    img = _ss(fn, Wp + 2 * pad, Hp + 2 * pad)
    img = _outlined(img, 0.025 * Wp)
    e = int(math.ceil(0.025 * Wp)) + 2
    return img, (pad + 0.5 * Wp + e, pad + 0.86 * Wp + e)


def hanging_kid(Hk, pose=0):
    """倒挂小人（moment f103-f126）：膝盖勾在杯沿上倒挂，蓝短裤、绿白横条长袖、黑短发朝下，两臂垂过头顶；
    粗黑描边约 2.5% 高、平涂。贴图里人是竖直倒挂的，勾点（膝窝）在贴图上方，返回 (贴图, 勾点)。pose 换手臂摆角。"""
    Wk = 0.5 * Hk
    pad = 0.08 * Hk
    def fn(d, im, k):
        u = Hk * k / 100; ox, oy = pad * k, pad * k
        P = lambda x, y: (ox + x * u, oy + y * u)
        lw = 2.4 * u
        sw = 3 if pose else -3
        # 小腿搭过杯沿（勾点在 (25, 8)）
        for j, dx in enumerate((-4, 4)):
            _line(d, [P(25 + dx, 10), P(30 + dx, 1), P(38 + dx, 3)], 7.5 * u, INK)
            _line(d, [P(25 + dx, 10), P(30 + dx, 1), P(38 + dx, 3)], 7.5 * u - 2 * lw, SKIN)
        # 大腿
        for dx in (-4, 4):
            _line(d, [P(25 + dx, 10), P(25 + dx * 1.2, 26)], 7.5 * u, INK)
            _line(d, [P(25 + dx, 10), P(25 + dx * 1.2, 26)], 7.5 * u - 2 * lw, SKIN)
        d.rounded_rectangle([*P(14, 24), *P(36, 40)], radius=3 * u, fill=(70, 150, 205, 255), outline=INK, width=int(lw))
        # 条纹上衣
        body = [P(13, 39), P(37, 39), P(36, 68), P(14, 68)]
        d.polygon(body, fill=WHITE)
        for j in range(6):
            y = 41 + j * 4.8
            d.rectangle([*P(13.5 + 0.03 * j, y), *P(36.5 - 0.03 * j, y + 2.4)], fill=(52, 140, 88, 255))
        d.line(body + [body[0]], fill=INK, width=int(lw))
        # 手臂：从肩（下端）垂过头顶
        for sx in (-1, 1):
            x0 = 25 + sx * 10
            arm = [P(x0, 64), P(x0 + sx * 4 + sw, 80), P(x0 + sx * 6 + sw * 1.5, 92)]
            _line(d, arm, 6.5 * u, INK); _line(d, arm, 6.5 * u - 2 * lw, (52, 140, 88, 255))
            _ell(d, *P(x0 + sx * 6 + sw * 1.5, 95), 3.2 * u, 3.2 * u, fill=SKIN, outline=INK, width=int(lw * 0.8))
        # 头朝下：脸在上、头发在下
        _ell(d, 25 * u + ox, 77 * u + oy, 11 * u, 10.5 * u, fill=SKIN, outline=INK, width=int(lw))
        d.chord([*P(13.5, 72), *P(36.5, 93)], 0, 180, fill=(22, 20, 22, 255))
        for sx in (-1, 1): _ell(d, *P(25 + sx * 4.5, 76), 1.4 * u, 1.6 * u, fill=INK)
        _ell(d, *P(25, 71.5), 1.8 * u, 1.4 * u, outline=INK, width=int(lw * 0.6))
    img = _ss(fn, Wk + 2 * pad, Hk + 2 * pad)
    return img, (pad + 0.25 * Hk, pad + 0.08 * Hk)


def drop_img(s):
    """白色小水滴（倒挂小人身下往下掉）。"""
    def fn(d, im, k):
        S = s * k
        d.polygon([(S / 2, 0), (S * 0.85, S * 0.6), (S * 0.15, S * 0.6)], fill=(250, 250, 250, 240))
        _ell(d, S / 2, S * 0.62, S * 0.36, S * 0.36, fill=(250, 250, 250, 240))
    return _ss(fn, s, s * 1.0)


def sound_wave(Ww, t, seed=0):
    """白色声波图标（旷野 f108-f131）：10 根高低不一的竖条，每帧按音乐重新跳一次高度。"""
    n = 11; Hh = 0.38 * Ww
    rng = np.random.default_rng(seed + int(t * FPS))
    base = np.array([0.35, 0.55, 0.8, 0.6, 1.0, 0.75, 0.9, 0.5, 0.7, 0.45, 0.3])
    hs = np.clip(base * rng.uniform(0.55, 1.15, n), 0.15, 1.0)
    def fn(d, im, k):
        bw = Ww * k / n
        for i, hv in enumerate(hs):
            x = (i + 0.5) * bw; hh = hv * Hh * k
            _line(d, [(x, Hh * k / 2 - hh / 2), (x, Hh * k / 2 + hh / 2)], 0.32 * bw, WHITE)
    return _ss(fn, Ww, Hh)


def music_staff(Ww, t):
    """白色手绘五线谱 + 2 个音符（旷野 f108-f131），音符随时间上下浮。"""
    Hh = 0.55 * Ww
    def fn(d, im, k):
        U = Ww * k
        for j in range(3):
            pts = [(U * x, U * (0.28 + j * 0.07 - 0.12 * x + 0.025 * math.sin(6 * x + j))) for x in np.linspace(0.02, 0.98, 30)]
            _line(d, pts, 0.012 * U, WHITE)
        for i, x in enumerate((0.3, 0.62)):
            yb = U * (0.3 - 0.12 * x + 0.03 * math.sin(2 * math.pi * (t * 1.6 + i * 0.4)))
            _ell(d, x * U, yb, 0.04 * U, 0.03 * U, fill=WHITE)
            _line(d, [(x * U + 0.035 * U, yb), (x * U + 0.035 * U, yb - 0.16 * U)], 0.014 * U, WHITE)
            _line(d, [(x * U + 0.035 * U, yb - 0.16 * U), (x * U + 0.09 * U, yb - 0.12 * U)], 0.014 * U, WHITE)
    return _ss(fn, Ww, Hh)


def think_bubble(Wb, t):
    """思考泡泡（一年秋 f140-f170）：三个递增小黑圈 + 白云朵泡泡，里面一团黑色乱线；每 2 帧重画一次乱线。"""
    rng = np.random.default_rng(int(t * FPS) // 2)
    def fn(d, im, k):
        U = Wb * k
        for i, (x, y, r) in enumerate(((0.12, 0.92, 0.035), (0.2, 0.8, 0.05), (0.3, 0.66, 0.065))):
            _ell(d, x * U, y * U, r * U, r * U, fill=WHITE, outline=INK, width=int(0.018 * U))
        cx, cy, R = 0.62 * U, 0.38 * U, 0.3 * U
        for a in range(0, 360, 45):
            _ell(d, cx + math.cos(math.radians(a)) * R * 0.75, cy + math.sin(math.radians(a)) * R * 0.6, R * 0.38, R * 0.34,
                 fill=WHITE, outline=INK, width=int(0.018 * U))
        _ell(d, cx, cy, R * 0.78, R * 0.6, fill=WHITE)
        pts = [(cx + rng.uniform(-0.45, 0.45) * R, cy + rng.uniform(-0.3, 0.3) * R) for _ in range(9)]
        _line(d, pts, 0.016 * U)
    return _ss(fn, Wb, Wb)


def burst(L, t, seed=0, col=(250, 185, 40), edge=(90, 40, 10)):
    """3 根黄橙楔形强调线（甜啦啦 f149-f169、第一批 07）：扇形排开，窄端朝物体、宽端朝外，深棕描边；
    每 2 帧长短和角度重新抖一次（±8°）。L = 最长一根长度。返回 (贴图, 扇形圆心在贴图里的位置)。"""
    rng = np.random.default_rng(seed * 1000 + int(t * FPS) // 2)
    S = 2.4 * L
    def fn(d, im, k):
        cx, cy = 0.15 * S * k, 0.85 * S * k
        for ang, ln, r0 in ((-62, 0.62, 0.32), (-22, 1.0, 0.28), (5, 0.78, 0.3)):
            a = math.radians(ang + rng.uniform(-8, 8))
            ln = ln * rng.uniform(0.8, 1.15) * L * k; r0 = r0 * L * k
            ux, uy = math.cos(a), math.sin(a); vx, vy = -uy, ux
            w0, w1 = 0.05 * L * k, 0.11 * L * k
            p = [(cx + ux * r0 + vx * w0, cy + uy * r0 + vy * w0), (cx + ux * (r0 + ln) + vx * w1, cy + uy * (r0 + ln) + vy * w1),
                 (cx + ux * (r0 + ln) - vx * w1, cy + uy * (r0 + ln) - vy * w1), (cx + ux * r0 - vx * w0, cy + uy * r0 - vy * w0)]
            d.polygon(p, fill=col + (255,))
            d.line(p + [p[0]], fill=edge + (255,), width=max(1, int(0.03 * L * k)), joint='curve')
    return _ss(fn, S, S), (0.15 * S, 0.85 * S)


# ======================================================================
# 识别与几何
# ======================================================================

def _segment_multi(frames, boxes=None, points=None):
    """多个物体一起逐帧抠（SAM2 视频跟踪，给框或给点），返回 [物体, 帧, 高, 宽] uint8；失败返回 None。"""
    if not perceive.available() or not frames or not (boxes or points): return None
    d = os.path.join(CACHE, 'd1seg_' + _fkey(frames, [[round(v, 4) for v in b] for b in (boxes or points)], 'p' if points else 'b')); npz = d + '.npz'
    if not os.path.exists(npz):
        os.makedirs(d, exist_ok=True); vid = os.path.join(d, 'v.mp4')
        fh, fw = frames[0].shape[:2]
        enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{fw}x{fh}',
                                '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', vid], stdin=subprocess.PIPE)
        for f in frames: enc.stdin.write(np.ascontiguousarray(f).tobytes())
        enc.stdin.close(); enc.wait()
        job = dict(op='track', video=vid, out=npz, **({'points': points} if points else {'boxes': boxes}))
        try: perceive.run_jobs([job], d)
        except Exception: return None
    if not os.path.exists(npz): return None
    m = np.load(npz)['masks']
    if m.shape[1] < len(frames): m = np.concatenate([m, np.repeat(m[:, -1:], len(frames) - m.shape[1], 1)], 1)
    return m


def _geom(m, sc, upright):
    """从一帧蒙版（小图）求几何，坐标换算到成片像素（乘 sc）。upright=True（杯子）时朝上方向只在 ±35° 内、长宽比不明显时就当正立。
    返回 dict：c 重心、up 朝上单位向量、top/bot 沿朝上方向的上下极值、Wr 杯口宽、Wb 杯身宽、uc 杯口横向中心偏移、area 面积占比、cut 被画面切掉的边。"""
    ys, xs = np.nonzero(m > 127)
    if len(xs) < 40: return None
    P = np.stack([xs, ys], 1).astype(np.float64) * sc
    c = P.mean(0); Q = P - c
    ev, evec = np.linalg.eigh(np.cov(Q.T))
    v = evec[:, 1]; ratio = math.sqrt(ev[1] / max(ev[0], 1e-6))
    if v[1] > 0: v = -v
    up = v
    if upright:
        if ratio < 1.25: up = np.array([0.0, -1.0])
        else:
            a = math.atan2(up[0], -up[1]); a = max(-math.radians(35), min(math.radians(35), a))
            up = np.array([math.sin(a), -math.cos(a)])
    right = np.array([-up[1], up[0]])
    vc, uc = Q @ up, Q @ right
    top, bot = np.percentile(vc, 99.6), np.percentile(vc, 0.4)
    Hh = top - bot
    def band(f0, f1):
        sel = (vc <= top - f0 * Hh) & (vc >= top - f1 * Hh)
        if sel.sum() < 8: return None
        return np.percentile(uc[sel], 2), np.percentile(uc[sel], 98)
    rim = [band(f, f + 0.06) for f in (0.0, 0.04, 0.08, 0.12, 0.16)]
    rim = [b for b in rim if b]
    if not rim: return None
    wr = max(b[1] - b[0] for b in rim); br = max(rim, key=lambda b: b[1] - b[0])
    body = [band(f, f + 0.08) for f in np.arange(0.2, 0.8, 0.08)]
    body = [b for b in body if b]
    wb = float(np.median([b[1] - b[0] for b in body])) if body else wr
    hgt, wid = m.shape
    cut = dict(l=xs.min() <= 1, r=xs.max() >= wid - 2, t=ys.min() <= 1, b=ys.max() >= hgt - 2)
    return dict(c=c, up=up, top=top, bot=bot, Wr=wr, Wb=wb, uc=(br[0] + br[1]) / 2, area=len(xs) / m.size, ratio=ratio, cut=cut)


def _smooth(series, sigma=1.3):
    """几何序列时间平滑：缺帧沿用最近的，角度先展开再平滑。返回每帧 (T 杯口中心, B 重心, 角度°, Wr, Wb, H, 可见)。"""
    n = len(series)
    ok = [g is not None for g in series]
    if not any(ok): return None
    idx = np.arange(n); good = idx[ok]
    def fill(f):
        ref = np.asarray(f(series[good[0]]), np.float64)
        vals = np.array([f(series[i]) if ok[i] else np.full(ref.shape, np.nan) for i in range(n)], np.float64)
        if vals.ndim == 1:
            vals = np.interp(idx, good, vals[good])
        else:
            vals = np.stack([np.interp(idx, good, vals[good, j]) for j in range(vals.shape[1])], 1)
        if n > 2: vals = _g1d(vals, sigma)
        return vals
    ang = np.array([math.degrees(math.atan2(g['up'][0], -g['up'][1])) if g else np.nan for g in series])
    a_ok = ang[ok]; a_ok = np.degrees(np.unwrap(np.radians(a_ok)))
    full = np.interp(idx, good, a_ok); full = _g1d(full, sigma)
    T = fill(lambda g: g['c'] + g['up'] * g['top'] + np.array([-g['up'][1], g['up'][0]]) * g['uc'])
    B = fill(lambda g: g['c'])
    Wr = fill(lambda g: g['Wr']); Wb = fill(lambda g: g['Wb']); H = fill(lambda g: g['top'] - g['bot'])
    out = []
    for i in range(n):
        out.append(dict(T=T[i], B=B[i], ang=full[i], Wr=Wr[i], Wb=Wb[i], H=H[i], vis=ok[i]))
    return out


def _g1d(v, sigma):
    v = np.asarray(v, np.float64)
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    pad = np.pad(v, [(r, r)] + [(0, 0)] * (v.ndim - 1), mode='edge')
    if v.ndim == 1: return np.convolve(pad, k, 'valid')
    return np.stack([np.convolve(pad[:, j], k, 'valid') for j in range(v.shape[1])], 1)


def _dirs(ang):
    a = math.radians(ang)
    up = np.array([math.sin(a), -math.cos(a)]); right = np.array([math.cos(a), math.sin(a)])
    return up, right


# ======================================================================
# 轨道
# ======================================================================

class ProductDecor(Track):
    """D1：杯子、瓶子、产品拟人包装。spec 可写：variant（见文件头）、name（名字标签/价签上的字）、name2（第二杯纸条上的字）。"""

    def __init__(self, spec, env):
        super().__init__(spec, env)
        self.state = {}

    # ---------- 镜头位解码好：找物体、抠轮廓、定变体 ----------
    def slot_ready(self, ctx, rel):
        w, h = self.w, self.h
        k0 = max(0, min(ctx.n - 1, int(round((self.t0 - ctx.s['t0']) * FPS))))
        k1 = max(k0 + 1, min(ctx.n, int(round((self.t1 - ctx.s['t0']) * FPS))))
        tag = f"包装 D1 {NAMES['D1']}"
        note = self.spec.get('note') or ''
        if '蝴蝶' in note:
            print(f'{tag}：原片这里是纸袋印花飞出镭射蝴蝶，不属于杯瓶拟人，跳过', flush=True); return
        if not perceive.available():
            print(f'{tag}：没装识别环境，找不到杯瓶，不画', flush=True); return
        SW, SH = 540, int(round(540 * h / w))
        small = [cv2.resize(f, (SW, SH), interpolation=cv2.INTER_AREA) for f in ctx.frames[k0:k1]]
        sc = w / SW
        det = _detect([small[0], small[len(small) // 2]], VOCAB, conf=0.1) or [[], []]
        objs = [o for o in det[0] if o['conf'] >= 0.1]
        targets = self._pick([o for o in objs if o['conf'] >= 0.2], ctx)
        if not targets:
            objs = [o for o in det[1] if o['conf'] >= 0.1]
            targets = self._pick([o for o in objs if o['conf'] >= 0.2], ctx)
            if targets:                                    # 物体半路才进画面：从中间那帧开始跟
                mid = len(small) // 2; k0 += mid; small = small[mid:]
        if not targets:
            print(f'{tag}：画面里没找到杯子、瓶子、甜筒或气球（或太小、被画面切掉大半），不画', flush=True); return
        masks = _segment_multi(small, [o['box'] for o in targets])
        if masks is None:
            print(f'{tag}：抠轮廓失败，不画', flush=True); return
        masks = self._repair(small, targets, masks, tag)
        geoms = []
        for i, o in enumerate(targets):
            upright = o['label'] in CUPS + ['ice cream cone', 'ice cream']
            geoms.append(_smooth([_geom(m, sc, upright) for m in masks[i]]))
        if geoms[0] is None:
            print(f'{tag}：抠出来的轮廓是空的，不画', flush=True); return
        cut = []
        for i in range(len(targets)):
            mm = masks[i][0] > 127
            cut.append(bool(mm[-2:].any()))
        variant, why = self._variant(targets, geoms, objs, note)
        name = self._name(ctx, targets[0])
        # 第二杯纸条：计划指定 > 物体名（够具体时）> 和第一杯同名时写「第二杯」
        name2 = ''
        if len(targets) > 1:
            name2 = self.spec.get('name2') or (ZH.get(targets[1]['label'], '') if targets[1]['label'] not in ('cup', 'glass') else '')
            if not name2 or name2 == name: name2 = '第二杯'
        self.state[rel] = dict(k0=k0, k1=k1, cut=cut, targets=targets, masks=masks, geoms=geoms, variant=variant, name=name, name2=name2,
                               sc=sc, seed=int(abs(hash(ctx.clip.get('id', ''))) % 97))
        objs_zh = '、'.join(ZH.get(o['label'], o['label']) for o in targets)
        print(f'{tag}：贴在{objs_zh}上，变体 {variant}（{why}），名字「{name}」' + (f'、第二杯「{name2}」' if variant in ('angry', 'duo') and name2 else ''), flush=True)

    def _repair(self, small, targets, masks, tag):
        """大特写的杯子（框几乎占满画面）SAM 常只抠出杯沿一圈：抠出来不到框面积 40% 时，改用框中心点提示重抠（要抠到框面积 60% 以上）；
        还不行就用框内椭圆 + 平面跟踪当蒙版（杯身贴图仍然跟着画面走，只是遮挡不精确）。"""
        SH, SW = small[0].shape[:2]
        masks = masks.copy()
        for i, o in enumerate(targets):
            b = o['box']; barea = (b[2] - b[0]) * (b[3] - b[1])
            fill = (masks[i][0] > 127).mean() / max(barea, 1e-6)
            if fill >= 0.4: continue
            pt = [[(b[0] + b[2]) / 2, b[1] + 0.6 * (b[3] - b[1])]]
            m2 = _segment_multi(small, points=pt)
            if m2 is not None and (m2[0][0] > 127).mean() / barea >= 0.6:          # 点提示常只抠到杯里的饮料，要够大才算抠到杯子
                masks[i] = m2[0]; print(f'{tag}：{ZH.get(o["label"], o["label"])}按框抠不全，改用中心点重抠', flush=True); continue
            q = np.float32([[b[0] * SW, b[1] * SH], [b[2] * SW, b[1] * SH], [b[2] * SW, b[3] * SH], [b[0] * SW, b[3] * SH]])
            quads = layers.plane_track(small, q, 0)
            for k_, qq in enumerate(quads):
                mm = np.zeros((SH, SW), np.uint8)
                c = qq.mean(0); ax = (np.linalg.norm(qq[1] - qq[0]) / 2, np.linalg.norm(qq[3] - qq[0]) / 2)
                cv2.ellipse(mm, (int(c[0]), int(c[1])), (int(ax[0]), int(ax[1])), 0, 0, 360, 255, -1)
                masks[i][k_] = mm
            print(f'{tag}：{ZH.get(o["label"], o["label"])}抠不出完整轮廓，用检测框 + 平面跟踪兜底', flush=True)
        return masks

    def _pick(self, objs, ctx):
        """挑要包装的物体：杯瓶甜筒气球，够大（占画面 0.6% 以上）、不被画面切掉一半以上；两个杯子并排时都要。"""
        def area(b): return (b[2] - b[0]) * (b[3] - b[1])
        cand = [o for o in objs if o['label'] in CUPS + BOTTLES + OTHERS and area(o['box']) >= 0.006]
        # 去掉重复框（同一个杯子被认成 cup 和 mug）
        keep = []
        for o in sorted(cand, key=lambda o: -o['conf']):
            b = o['box']
            if any(_iou(b, k['box']) > 0.5 for k in keep): continue
            keep.append(o)
        # 正在倒东西的壶/碗不算（它在上面，杯子在下面）
        keep.sort(key=lambda o: -(o['conf'] ** 0.5) * area(o['box']) ** 0.5)
        if len(keep) > 1:
            # 第二个只要「并排」的：大小相差不到 3 倍、竖直方向有重叠（倒东西的碗、远处的杯子不算）
            a, b = keep[0]['box'], keep[1]['box']
            ov = min(a[3], b[3]) - max(a[1], b[1])
            if not (1 / 3 < area(a) / max(area(b), 1e-6) < 3 and ov > 0.4 * min(a[3] - a[1], b[3] - b[1])): keep = keep[:1]
        return keep[:2]

    def _variant(self, targets, geoms, objs, note):
        v = self.spec.get('variant')
        if v in VARIANTS: return v, '计划指定'
        for kw, vv in NOTE_WORDS:
            if kw in note:
                if vv in ('cry', 'angry', 'kawaii', 'xd', 'listen', 'crab', 'rim') and targets[0]['label'] == 'balloon': break
                return vv, f'模板原片这一刻是「{note[:16]}」'
        o = targets[0]; g = geoms[0]
        lab = o['label']
        if lab == 'balloon': return 'wow', '气球会滚会飘，配问号脸跟着转'
        if lab in ('ice cream', 'ice cream cone'): return 'burst', '甜筒配强调线'
        if lab in BOTTLES:
            angs = [x['ang'] for x in g]
            lying = abs(np.median(angs)) > 50 or (np.ptp(angs) > 30)
            if lying: return 'wow', '瓶子躺倒或在滚，配问号脸跟着瓶身转'
            return 'kawaii', '瓶子立着，在瓶标上画颜文字脸和小手'
        # 杯子：有东西正往里倒
        cb = o['box']
        for p in objs:
            pb = p['box']
            if p['label'] in POURERS + BOTTLES and p['conf'] >= 0.2 and (pb[1] + pb[3]) / 2 < cb[1] + 0.1 * (cb[3] - cb[1]) \
                    and min(pb[2], cb[2]) - max(pb[0], cb[0]) > -0.08:
                return 'rim', f'有{ZH.get(p["label"], p["label"])}正往杯里倒，杯沿倒挂一个被淋湿的小人'
        if len(targets) > 1 and geoms[1] is not None: return 'angry', '两杯并排，一杯生气拟人挂价签、另一杯贴撕边纸条'
        Ws = [x['Wr'] for x in g]
        grow = Ws[-1] / max(1e-6, Ws[0])
        held = any(p['label'] == 'hand' and p['conf'] >= 0.15 and _iou_in(p['box'], cb) > 0.05 for p in objs)
        if grow > 1.25: return 'cry', f'杯子朝镜头靠近（放大 {grow:.2f} 倍），像被递过来，配哭脸和名字标签'
        if held: return 'xd', '杯子被手拿着，配 XD 大笑脸'
        return 'kawaii', '杯子放着不动，配颜文字脸、小手和名字标签'

    def _name(self, ctx, o):
        if self.spec.get('name'): return self.spec['name']
        subj = ''
        try:
            p = os.path.join(os.path.dirname(os.path.dirname(ctx.clip['proxy'])), 'footage_notes.json')
            subj = json.load(open(p)).get(ctx.clip['id'], {}).get('subject', '')
        except Exception: pass
        for kw, nm in DRINK_WORDS:
            if kw in subj:
                if nm in ('塑料瓶', '瓶子') and o['label'] not in BOTTLES: continue
                return nm
        return ZH.get(o['label'], '杯子')

    # ---------- 每帧画 ----------
    def draw(self, ctx, rel, k, t, top, behind):
        st = self.state.get(rel)
        if not st or not (st['k0'] <= k < st['k1']): return
        j = k - st['k0']
        v = st['variant']
        g = st['geoms'][0][min(j, len(st['geoms'][0]) - 1)]
        if not g['vis']: return
        S = self.S
        lab = st['targets'][0]['label']
        if v == 'cry':
            self._face(ctx, top, st, 0, j, 'cry')
            self._label(top, st, 0, j)
        elif v == 'angry':
            self._face(ctx, top, st, 0, j, 'angry')
            self._arms(top, st, 0, j, t, tag=True)
            if len(st['targets']) > 1 and st['geoms'][1] is not None:
                self._strip(ctx, top, st, 1, j)
        elif v == 'kawaii':
            self._face(ctx, top, st, 0, j, 'kawaii')
            self._hands(top, st, 0, j)
            if lab not in BOTTLES: self._label(top, st, 0, j)
        elif v == 'xd':
            self._face(ctx, top, st, 0, j, 'xd')
        elif v == 'wow':
            self._face(ctx, top, st, 0, j, 'wow')
        elif v == 'label':
            self._label(top, st, 0, j)
        elif v == 'strip':
            self._strip(ctx, top, st, 0, j)
        elif v == 'burst':
            self._burst(top, st, 0, j, t)
        elif v in ('listen', 'crab', 'rim'):
            for i in range(len(st['targets'])):
                if st['geoms'][i] is None: continue
                # 两个杯子时：耳机小人一男一女；螃蟹 + 倒挂小人（moment 那一镜）；倒挂小人只挂一个
                if v == 'listen': self._listener(top, st, i, j, t, girl=bool(i))
                elif v == 'crab': (self._crab if i == 0 else self._rim)(top, st, i, j, t)
                elif v == 'rim' and i == 0: self._rim(top, st, i, j, t, bubble='思考' in (self.spec.get('note') or ''))

    # ---------- 几何取值 ----------
    def _g(self, st, i, j):
        gs = st['geoms'][i]
        return gs[min(j, len(gs) - 1)]

    def _clip_mask(self, st, i, j, ctx):
        m = st['masks'][i][min(j, st['masks'].shape[1] - 1)].copy()
        # 杯身印字、反光会在轮廓里抠出小洞，脸的黑线经过就被切碎：轮廓内部的小洞（< 轮廓面积 1.5%）补满，
        # 大块的（真挡在杯前的手指）保留
        cs, hier = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is not None:
            tot = max(1.0, float((m > 127).sum()))
            for c, hh in zip(cs, hier[0]):
                if hh[3] >= 0 and cv2.contourArea(c) < 0.015 * tot: cv2.drawContours(m, [c], -1, 255, -1)
        m = cv2.resize(m, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))
        return cv2.GaussianBlur(m, (0, 0), 1.0 * self.S).astype(np.float32) / 255

    def _paste_clipped(self, top, img, center, angle, st, i, j, ctx):
        """贴在物体表面上的东西：先贴到临时层，再按物体蒙版裁（被手指挡住的部分不画）。
        这一帧贴图超过 15% 落在轮廓外时不裁（轮廓本身不可信），否则脸会被切掉一块。"""
        lay = Image.new('RGBA', (self.w, self.h), (0, 0, 0, 0))
        paste(lay, img, center, angle=angle)
        bb = lay.getbbox()
        if not bb: return
        m = self._clip_mask(st, i, j, ctx)
        a = np.array(lay)
        al = a[..., 3].astype(np.float32)
        # 贴图大半落在轮廓外 = 轮廓没抠对（大特写只抠到杯里的饮料），这时不裁，免得脸缺一块
        if (al * m).sum() >= 0.85 * al.sum():
            a[..., 3] = (al * m).astype(np.uint8)
        top.alpha_composite(Image.fromarray(a, 'RGBA'))

    # ---------- 脸 ----------
    def _face(self, ctx, top, st, i, j, kind):
        g = self._g(st, i, j); up, right = _dirs(g['ang'])
        lab = st['targets'][i]['label']
        bottle = lab in BOTTLES or lab == 'balloon'
        W = g['Wb'] if bottle else g['Wr']
        W = min(W, 0.9 * self.w)
        if bottle:
            ctr = g['B'] - up * 0.05 * g['H']
        else:
            depth = {'cry': 0.42, 'angry': 0.36, 'kawaii': 0.45, 'xd': 0.55, 'wow': 0.45}[kind]
            ctr = g['T'] - up * depth * W
            if g['H'] < 1.05 * W and not st['cut'][i]:
                # 俯看、能看见杯口里面（杯身矮于杯口宽）：脸画在杯口前沿下面的杯壁上，不画进饮料里
                ctr = g['T'] - up * 0.7 * g['H']
                W = min(W, 1.1 * g['H'])
        lw_min = 3.5 * self.S                              # 五官黑线最细 3.5px（按 1080 宽），小脸也不断不虚
        if kind == 'cry':
            # 脸宽两头封顶：占杯口宽 43%（原片冰淇淋杯），且不超过画面宽 13%（甜啦啦 3.0s 实测眉梢到眉梢 137/1080），
            # 杯子怼到镜头前时脸不跟着铺满杯口。可见宽 ≈ 3.1 倍眼宽
            e = min(0.14 * W, 0.13 * self.w / 3.1)
            img = face_cry(e, lw_min); fw = 4.0 * e
        elif kind == 'angry': img = face_angry(0.21 * W); fw = 3.0 * 0.21 * W
        elif kind == 'kawaii':
            # 第 1 帧略淡一下就到全不透明（原片是直接出现，不做长淡入）
            img = face_kawaii(0.17 * W, alpha=(0.7, 1.0)[min(j, 1)], lw_min=lw_min); fw = 4.4 * 0.17 * W
        elif kind == 'xd': img = face_xd(0.62 * W, lw_min); fw = 0.62 * W
        else:
            mouth = (j // 5) % 2
            img = face_wow(0.18 * W, mouth); fw = 4.6 * 0.18 * W
        if kind == 'angry':
            # 💢 在脸右上角（甜啦啦 f216：冰淇淋右上，约杯口宽 12%）
            an = props.emoji('💢', 0.12 * W)
            paste(top, an, tuple(ctr + right * 0.27 * W + up * 0.2 * W), angle=g['ang'])
        # 圆柱包裹只留轻微弧度（ratio 封顶 0.6，两边最多压窄约 18%），压太狠会把两侧睫毛、眉毛压成细碎短线
        if not bottle and kind != 'wow': img = _cyl(img, min(0.6, fw / max(W, 1)))
        img = _soft(img, self.S)
        if kind == 'wow':
            paste(top, img, tuple(ctr), angle=g['ang'])         # 问号伸出物体外，不裁
        else:
            self._paste_clipped(top, img, tuple(ctr), g['ang'], st, i, j, ctx)

    def _hands(self, top, st, i, j):
        """颜文字小手：杯/瓶身两侧各一根两端圆头的黑短竖线，每 3 帧上下换位（一只举起一只放下），像在挥手。"""
        g = self._g(st, i, j); up, right = _dirs(g['ang'])
        lab = st['targets'][i]['label']
        W = g['Wb'] if lab in BOTTLES else g['Wr']
        ctr = (g['B'] if lab in BOTTLES else g['T'] - up * 0.5 * W)
        ph = (j // 3) % 2
        L, lw = 0.2 * W, max(2.0, 0.045 * W)
        def stick(d, im, k):
            _line(d, [(lw * k, lw * k), (lw * k, (L + lw) * k)], lw * k)
        img = _ss(stick, 2 * lw, L + 2 * lw)
        for sx in (-1, 1):
            lift = (0.12 if (ph == 0) == (sx < 0) else -0.04) * W
            half = (g['Wb'] / 2 if lab in BOTTLES else g['Wr'] / 2)
            p = ctr + right * sx * (half + 0.06 * W) + up * lift
            paste(top, img, tuple(p), angle=g['ang'] + sx * 12)

    def _arms(self, top, st, i, j, t, tag=False):
        """S 形小手臂（甜啦啦 f211-f243）：杯身左右各一条约杯口宽 2% 粗的黑细线，从杯口下方杯侧伸出，
        先外弯再内收成 S，末端一个小黑圆点当手；左手挂价签，价签以手为轴轻轻摆（±5°，约 0.8 秒一个来回）。"""
        g = self._g(st, i, j); up, right = _dirs(g['ang'])
        W = g['Wr']
        lw = max(2.0, 0.022 * W); r = max(2.5, 0.034 * W)
        base = g['T'] - up * 0.42 * W
        hands = []
        lay = Image.new('RGBA', (self.w, self.h), (0, 0, 0, 0))
        def fn_all(d, im, k):
            for sx in (-1, 1):
                def L(x, y): return tuple((base + right * (sx * (0.5 * W + x * W)) - up * (y * W)) * k)
                pts = _bez(L(-0.02, 0), L(0.13, -0.05), L(0.14, 0.12), L(0.05, 0.14)) + _bez(L(0.05, 0.14), L(-0.03, 0.16), L(-0.02, 0.27), L(0.06, 0.29))
                _line(d, pts, lw * k)
                hx, hy = L(0.06, 0.29)
                _ell(d, hx, hy, r * k, r * k, fill=INK)
        # 直接画在整幅图层上（2 倍超采样太大，按 1 倍画再柔化）
        d = ImageDraw.Draw(lay); fn_all(d, lay, 1)
        top.alpha_composite(lay.filter(ImageFilter.GaussianBlur(0.35 * self.S)))
        if tag and st['name']:
            hand = base + right * (-(0.5 * W + 0.06 * W)) - up * (0.29 * W)
            ti, hole = price_tag(st['name'], 0.2 * W)
            swing = 5 * math.sin(2 * math.pi * t / 0.8)
            # 以孔为锚点：先把孔放到贴图中心再转
            big = Image.new('RGBA', (ti.width * 2, ti.height * 2), (0, 0, 0, 0))
            big.alpha_composite(ti, (int(ti.width - hole[0]), int(ti.height - hole[1])))
            paste(top, _soft(big, self.S), tuple(hand), angle=g['ang'] + swing)

    # ---------- 名字类 ----------
    def _label(self, top, st, i, j):
        """白点引线胶囊：圆点钉在杯口下方偏左一点，胶囊横在旁边（靠画面右边时翻到左边）；字高 2.4% 画高，跟物体远近轻微缩放。"""
        if not st['name']: return
        g = self._g(st, i, j); up, right = _dirs(g['ang'])
        g0 = self._g(st, i, 0)
        lab = st['targets'][i]['label']
        W = g['Wb'] if lab in BOTTLES else g['Wr']
        dot = (g['B'] + up * 0.3 * g['H']) if lab in BOTTLES else (g['T'] - up * 0.12 * W - right * 0.08 * W)
        if 'side' not in st: st['side'] = 1 if dot[0] < 0.62 * self.w else -1
        zoom = float(np.clip((g['Wr'] / max(g0['Wr'], 1)) ** 0.5, 0.7, 1.6))
        img, anc = capsule(st['name'], 0.024 * self.h * zoom, st['side'])
        img = _soft(img, self.S)
        paste(top, img, (dot[0] - anc[0] + img.width / 2, dot[1] - anc[1] + img.height / 2))

    def _strip(self, ctx, top, st, i, j):
        """撕边纸条贴在杯口正面（第二杯）：宽约杯口宽 75%，逆时针约 5°，字是第二杯的名字。"""
        txt = st['name2'] if i else st['name']
        if not txt: return
        g = self._g(st, i, j); up, right = _dirs(g['ang'])
        W = g['Wr']
        img = _soft(torn_strip(txt, 0.75 * W), self.S)
        paste(top, img, tuple(g['T'] - up * 0.16 * W), angle=g['ang'] - 5)

    def _burst(self, top, st, i, j, t):
        g = self._g(st, i, j); up, right = _dirs(g['ang'])
        W = g['Wr']
        L = float(np.clip(0.6 * W, 0.05 * self.w, 0.11 * self.w))
        img, anc = burst(L, t, st['seed'])
        p = g['T'] + right * 0.5 * W + up * 0.05 * W
        paste(top, _soft(img, self.S), (p[0] - anc[0] + img.width / 2, p[1] - anc[1] + img.height / 2))

    # ---------- 小人 ----------
    def _listener(self, top, st, i, j, t, girl=False):
        """戴耳机小人坐在杯口前沿（旷野）：身宽约杯口宽 40%（贴图宽 62%，原片 f120 男孩宽 98px、杯盖宽 244px），屁股压在杯口前沿；每 4 帧换一次摆动姿势；
        男孩头左上方跳动的声波，女孩头右上方五线谱音符。"""
        g = self._g(st, i, j); up, right = _dirs(g['ang'])
        W = g['Wr']
        seat = g['T'] - up * 0.14 * W
        img, sp = chibi_listener(0.62 * W, girl=girl, pose=(j // 4) % 2)
        img = _soft(img, self.S)
        paste(top, img, (seat[0] - sp[0] + img.width / 2, seat[1] - sp[1] + img.height / 2 + (1 if (j // 4) % 2 else 0) * self.S))
        head = seat + up * 0.62 * 0.6 * W
        if girl:
            ic = music_staff(0.36 * W, t); p = head + right * 0.36 * W + up * 0.2 * W
        else:
            ic = sound_wave(0.32 * W, t, st['seed']); p = head - right * 0.36 * W + up * 0.14 * W
        sh = ic.split()[3].point(lambda a: int(a * 0.35))
        shadow = Image.new('RGBA', ic.size, (0, 0, 0, 255)); shadow.putalpha(sh)
        paste(top, shadow.filter(ImageFilter.GaussianBlur(1.5 * self.S)), tuple(p + np.array([1, 1.5]) * self.S))
        paste(top, _soft(ic, self.S), tuple(p))

    def _crab(self, top, st, i, j, t):
        """杯盖上挥钳小螃蟹（moment f103-f126）：宽约杯口宽 60%，3 张 GIF 式循环，每 3 帧一换，带深色投影。"""
        g = self._g(st, i, j); up, right = _dirs(g['ang'])
        W = g['Wr']
        key = ('crab', int(0.6 * W / 4))
        if st.get('crab_key') != key: st['crab'] = props.crab_frames(int(0.6 * W)); st['crab_key'] = key
        img = st['crab'][(j // 3) % 3]
        p = g['T'] - up * 0.05 * W + up * 0.26 * W
        paste(top, _soft(img, self.S), tuple(p), angle=g['ang'])

    def _rim(self, top, st, i, j, t, bubble=False):
        """倒挂小人（moment f103-f126）：膝窝勾在杯口左沿，人往杯外倒挂，身高约杯口宽 70%；
        每 3 帧换一次摆角（±7°），头下方白色水滴一颗颗往下掉。bubble=True 时头旁加思考泡泡（一年秋）。"""
        g = self._g(st, i, j); up, right = _dirs(g['ang'])
        W = g['Wr']
        # 挂在杯子外侧空间大的一边（原片挂左沿；左边快到画面边了就挂右沿）
        side = -1 if g['T'][0] - 0.5 * W > 0.4 * W else 1
        hook = g['T'] + right * side * 0.47 * W - up * 0.06 * W
        ph = (j // 3) % 2
        img, hp = hanging_kid(0.72 * W, pose=ph)
        if side > 0: img = img.transpose(Image.FLIP_LEFT_RIGHT); hp = (img.width - hp[0], hp[1])
        swing = -side * (28 + (7 if ph else -7))          # 身体往杯外斜着挂（贴图顺时针为正）
        big = Image.new('RGBA', (img.width * 2, img.height * 2), (0, 0, 0, 0))
        big.alpha_composite(img, (int(img.width - hp[0]), int(img.height - hp[1])))
        paste(top, _soft(big, self.S), tuple(hook), angle=g['ang'] + swing)
        # 头的位置：勾点沿身体方向往下 0.77 个身高
        a = math.radians(g['ang'] + swing)
        down = np.array([-math.sin(a), math.cos(a)])
        head = hook + down * 0.8 * 0.72 * W
        ds = max(4.0, 0.045 * W)
        for n in range(4):                                # 4 颗水滴错开出生，0.5 秒落下 0.5 个杯口宽后消失
            ph_ = ((j + n * 4) % 15) / 15
            p = head + np.array([(n - 1.5) * 0.06 * W, 0.05 * W + ph_ * 0.5 * W])
            dimg = drop_img(ds)
            al = 1.0 if ph_ < 0.75 else (1 - ph_) / 0.25
            paste(top, dimg, tuple(p), alpha=al)
        if bubble:
            bb = think_bubble(0.38 * W, t)
            paste(top, _soft(bb, self.S), tuple(hook - right * side * 0.05 * W + up * 0.3 * W))


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def _iou_in(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


REGISTRY = {'D1': ProductDecor}
NAMES = {'D1': '杯瓶拟人'}

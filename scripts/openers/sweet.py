"""甜啦啦（a1_tianlala）的开场轨道：A4 毛笔歌词落地。"""
import math
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from common import FPS, find_font
import props
import effects as fx
import layers
from .base import Track, ease_out, ease_in_out, interp_track, paste, _mat_pt, _mat_scale, _box_center, song_parts


# ======================================================================
# A4 甜啦啦：毛笔歌词字从天而降、落地压扁回弹、互相碰撞、跟着字走的软投影
# ======================================================================

# 每个字：(帧, 中心 x, 字白色部分底边 y, 横向拉伸 sx, 纵向拉伸 sy)，x / y 为 3:4 卡片内归一化（原片卡片 942×1268 @ (69,324)）
# f4「要」是从卡片上沿外整字掉进来、被上沿裁掉的拉长形态（底边 y 411），不是压扁；f24「道」整字可见、确实是缩小的 (.88, .79)
def _n(x, y): return ((x - 69) / 942, (y - 324) / 1268)
_A4_RAW = [
    [(4, 560, 411, .76, 1.41), (5, 560, 725, .76, 1.41), (6, 561, 1018, .77, 1.37), (7, 561, 1271, .81, 1.31), (8, 562, 1481, 1.30, .81),
     (9, 553, 1458, 1.30, .79), (10, 539, 1398, 1.19, .92), (11, 525, 1351, 1.08, 1.04), (12, 511, 1315, .97, 1.16), (13, 496, 1290, .88, 1.28),
     (14, 483, 1275, .87, 1.33), (15, 471, 1270, .88, 1.35), (16, 463, 1271, .89, 1.36), (17, 452, 1277, .91, 1.38), (18, 439, 1296, .92, 1.40),
     (19, 424, 1326, .94, 1.41), (20, 411, 1366, .98, 1.40), (21, 397, 1416, 1.01, 1.39), (22, 383, 1476, 1.03, 1.37), (23, 371, 1537, 1.03, 1.07),
     (24, 374, 1522, 1.0, .97), (25, 388, 1489, .92, .97), (26, 401, 1471, .83, .98), (27, 406, 1469, .76, 1.0), (28, 406, 1469, .77, .99),
     (29, 413, 1480, .79, .99), (30, 423, 1506, .81, .99), (31, 412, 1528, 1.1, .92), (32, 400, 1530, 1.15, .9), (33, 394, 1528, 1.03, 1.0),
     (34, 385, 1529, 1.03, 1.0), (35, 369, 1534, 1.0, 1.01), (36, 357, 1539, .95, .98)],
    [(15, 853, 867, 1.07, 1.44), (16, 856, 1395, 1.68, .68), (17, 837, 1326, 1.71, .68), (18, 813, 1160, 1.56, .80), (19, 787, 1029, 1.41, .97),
     (20, 763, 928, 1.26, 1.15), (21, 738, 855, 1.11, 1.33), (22, 713, 808, 1.09, 1.38), (23, 690, 788, 1.11, 1.38), (24, 679, 788, 1.13, 1.38),
     (25, 659, 799, 1.15, 1.38), (26, 632, 844, 1.17, 1.39), (27, 606, 918, 1.21, 1.38), (28, 578, 1023, 1.23, 1.38), (29, 550, 1154, 1.26, 1.36),
     (30, 521, 1316, 1.29, 1.32), (31, 515, 1455, 1.45, .8), (32, 528, 1440, 1.4, .82), (33, 545, 1375, 1.17, .83), (34, 583, 1326, 1.07, .91),
     (35, 597, 1318, 1.0, 1.01), (36, 607, 1319, 1.01, 1.0)],
    [(24, 916, 548, .88, .79), (25, 918, 881, .88, 1.09), (26, 918, 1171, .90, 1.03), (27, 914, 1399, 1.31, .68), (28, 902, 1371, 1.32, .69),
     (29, 888, 1297, 1.23, .74), (30, 874, 1238, 1.14, .81), (31, 859, 1196, 1.05, .89), (32, 846, 1166, .97, .98), (33, 832, 1146, .97, 1.0),
     (34, 819, 1138, .99, 1.01), (35, 810, 1137, 1.0, 1.0), (36, 797, 1142, 1.02, 1.0)]]
A4_KEYS = [[(f, _n(x, y) + (sx, sy)) for f, x, y, sx, sy in ch] for ch in _A4_RAW]
# 静止时白色部分宽×高（1080×1440 画面，f35-f36 实测）：要 159×190、知 165×183、道 132×183，瘦高型
A4_REST = [(159, 190), (165, 183), (132, 183)]
A4_TILT = [-2.0, -1.0, 3.0]          # 落定后的固定倾斜（f33-f36 实测，顺时针为正）
# 毛笔字体：直立、超粗、方头的毛笔楷（Yuji Boku，OFL）；缺字时整句换 Kaiti SC Black / 马善政，膨胀量按各自笔画粗细定，
# 目标是白色部分占外框 43-51%（f36 实测「道」0.43、「知」0.46、「要」0.51）
A4_FONTS = [('YujiBoku*', 0, 0.075), ('Kaiti.ttc', 5, 0.05), ('MaShanZheng*', 0, 0.09)]
INK, PAPER = (12, 12, 14), (244, 244, 246)
# 第二镜 C6 碎裂优先碎的东西：非人物体（原片碎的是三叶草气球的一片；问号砖这类方块装置常被检测成 traffic light / clock）。
# 碎一瓣还是整个碎、在哪一帧碎由 effects.shatter 按物体形状和素材里的打击动作判断
SHATTER_LABELS = fx.SHATTER_LABELS


def _covers(path, idx, chars):
    try:
        from fontTools.ttLib import TTFont
        cmap = TTFont(path, fontNumber=idx, lazy=True).getBestCmap()
        return all(ord(c) in cmap for c in chars)
    except Exception:
        return True


def _pick_font(chars):
    for pat, idx, grow in A4_FONTS:
        try: p = find_font(pat)
        except FileNotFoundError: continue
        try: ImageFont.truetype(p, 20, index=idx)
        except Exception: continue
        if _covers(p, idx, chars): return p, idx, grow
    return find_font('PingFang.ttc', 'NotoSansCJK*'), 0, 0.08


def brush_mask(ch, size, font, seed=0):
    """毛笔字的白色部分（L 图，0-255）：字形加粗后缩放到 size=(宽, 高)，边缘用低频噪声做 1-2px 的干笔毛刺。不含描边。"""
    path, idx, grow = font
    f = ImageFont.truetype(path, 400, index=idx)
    im = Image.new('L', (640, 640), 0)
    ImageDraw.Draw(im).text((320, 320), ch, font=f, fill=255, anchor='mm')
    a = np.array(im)
    if not a.any(): a[300:340, 300:340] = 255
    ys, xs = np.nonzero(a > 127); a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    k = int(grow * a.shape[0]) | 1
    a = cv2.dilate(np.pad(a, k), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    ys, xs = np.nonzero(a > 127); a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    tw, th = max(4, int(size[0] * 2)), max(4, int(size[1] * 2))       # 两倍分辨率做毛刺，再缩回
    a = cv2.resize(a, (tw, th), interpolation=cv2.INTER_AREA)
    p = 8; a = np.pad(a, p); hh, ww = a.shape
    rng = np.random.default_rng(seed)
    def nz(cell):
        g = rng.normal(0, 1, (hh // cell + 2, ww // cell + 2)).astype(np.float32)
        return cv2.resize(g, (ww, hh), interpolation=cv2.INTER_CUBIC)
    amp = 1.6 * size[1] / 183                                          # 毛刺起伏约 1-2px（静止字高 183 时）
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    a = cv2.remap(a, xx + nz(10) * amp, yy + nz(10) * amp, cv2.INTER_LINEAR)
    a = cv2.resize(a, (ww // 2, hh // 2), interpolation=cv2.INTER_AREA)
    ys, xs = np.nonzero(a > 40)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _blob(w_, h_, seed):
    """不规则软椭圆（影子用）：椭圆边缘按低频起伏扰动约 ±14% 半径。"""
    W_, H_ = int(w_ * 1.4) + 4, int(h_ * 1.6) + 4
    yy, xx = np.mgrid[0:H_, 0:W_].astype(np.float32)
    dx, dy = (xx - W_ / 2) / (w_ / 2), (yy - H_ / 2) / (h_ / 2)
    ang = np.arctan2(dy, dx)
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 2 * math.pi, 3)
    r = 1 + 0.14 * (np.sin(2 * ang + ph[0]) * 0.5 + np.sin(3 * ang + ph[1]) * 0.35 + np.sin(5 * ang + ph[2]) * 0.15)
    return (np.hypot(dx, dy) <= r).astype(np.float32)


class BrushLyrics(Track):
    ORIGIN = 4                                    # 原片第 4 帧第一个字入画
    """A4：毛笔歌词字依次从天而降（落地压扁、空中拉长、弹跳、字和字相撞），每个字左下方跟着一团软投影；
    每个字的位置和形变逐帧取自原片。文字：hook.text，默认取模板第一句歌词的前三个字。
    画法：先把所有字形变后的白色部分并成一张图，再统一膨胀出黑描边（每侧约 8px，左下多一层硬厚边），
    所以字被压扁拉长时描边宽度不变，两个字相撞时共用一圈描边。"""

    def __init__(self, spec, env):
        super().__init__(spec, env)
        txt = spec.get('text')
        if not txt:
            ly = env['tpl'].get('lyrics') or []
            txt = ''.join(c for c in (ly[0][2] if ly else '') if '一' <= c <= '鿿')[:3]
        chars = [c for c in (txt or env['plan'].get('name') or 'ODD') if not c.isspace()][:3]
        font = _pick_font(''.join(chars))
        k = self.w / 1080
        self.chars = [(brush_mask(c, (A4_REST[i][0] * k, A4_REST[i][1] * k), font, seed=i), A4_KEYS[i], A4_TILT[i])
                      for i, c in enumerate(chars)]
        # 下一镜的 C6 碎裂优先碎一个非人物体（气球、招牌、海报……），这里替它登记要抠的轮廓
        slots = env['tpl'].get('slots') or []
        if len(slots) > 1 and any(e.get('id') == 'C6' for e in slots[1].get('effects') or []) \
                and env['plan'].get('template_effects', True):
            self.NEEDS = {1: {'shatter': {'labels': list(SHATTER_LABELS)}}}

    def draw(self, ctx, rel, k, t, top, behind):
        f = self.f_of(t)
        W_, H_ = self.w, self.h
        k_ = W_ / 1080
        ink = np.zeros((H_, W_), np.float32)             # 所有字的白色部分（并集）
        shadows = np.zeros((H_, W_), np.float32)
        live = False
        for i, (m, keys, tilt) in enumerate(self.chars):
            if f < keys[0][0] or f > keys[-1][0] + 400: continue
            x, y, sx, sy = interp_track(keys, f)
            cx, by = x * W_, y * H_
            mw, mh = max(2, int(m.shape[1] * sx)), max(2, int(m.shape[0] * sy))
            g = cv2.resize(m, (mw, mh), interpolation=cv2.INTER_AREA if sx * sy < 1 else cv2.INTER_LINEAR).astype(np.float32)
            # 倾斜：落定前一直带着同一个角度（原片空中和落地都是同一倾角）
            if tilt:
                pad = int(max(mw, mh) * 0.15) + 2
                g = np.pad(g, pad)
                R = cv2.getRotationMatrix2D((g.shape[1] / 2, g.shape[0] - pad), -tilt, 1.0)
                g = cv2.warpAffine(g, R, (g.shape[1], g.shape[0]), flags=cv2.INTER_LINEAR)
                ox, oy = cx - g.shape[1] / 2, by - (g.shape[0] - pad)
            else:
                ox, oy = cx - mw / 2, by - mh
            _max_into(ink, g, int(round(ox)), int(round(oy)))
            live = True
            # 软投影：跟着字走，中心在白色底边下方 4.5%H、往左 0.65 倍字宽（光从右上来，f7/f14/f26 实测）；压扁落地时被字盖住，减半；
            # 离接下来 10 帧的落脚点越高越淡，高出 0.35H 就没有（原片字在树丛、天空高度时看不到影子）
            ground = max(interp_track(keys, f + j)[1] for j in range(0, 11)) * H_
            fade = max(0.0, 1 - (ground - by) / (0.35 * H_))
            ww = mw
            sw, sh = 1.2 * ww, 0.4 * ww
            b = _blob(sw, sh, seed=i) * (125 / 255) * (0.5 if sy < 0.85 else 1.0) * fade
            _max_into(shadows, b, int(round(cx - 0.65 * ww - b.shape[1] / 2)), int(round(by + 0.045 * H_ - b.shape[0] / 2)))
        if not live: return
        ys, xs = np.nonzero(ink > 8)
        pad = int(60 * k_)
        y0, y1 = max(0, ys.min() - pad), min(H_, ys.max() + pad)
        x0, x1 = max(0, xs.min() - pad), min(W_, xs.max() + pad)
        a = ink[y0:y1, x0:x1]
        # 黑描边：每侧约 10px（0.009 画宽），再把白色往左下平移 (-1.2%W, +0.4%W) 膨胀一层硬厚边，最后闭运算把小于约 25px 的笔画缝填黑
        kk = 2 * round(0.009 * W_) + 1
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk))
        st = cv2.dilate(a, ker)
        dx, dy = int(round(-0.012 * W_)), int(round(0.004 * W_))
        sh_ = np.zeros_like(a)
        sh_[max(0, dy):a.shape[0] + min(0, dy), max(0, dx):a.shape[1] + min(0, dx)] = \
            a[max(0, -dy):a.shape[0] - max(0, dy), max(0, -dx):a.shape[1] - max(0, dx)]
        st = np.maximum(st, cv2.dilate(sh_, ker))
        kc = int(25 * k_) | 1
        st = cv2.morphologyEx(st, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
        st = cv2.GaussianBlur(st, (0, 0), 0.6 * k_) / 255
        # 影子（高斯模糊 0.016 画宽，边缘看起来软约 10-15px）先画，描边和白字盖在上面
        sb = cv2.GaussianBlur(shadows, (0, 0), 0.016 * W_)
        lay = np.zeros((H_, W_, 4), np.float32)
        lay[..., 3] = sb
        sl = (slice(y0, y1), slice(x0, x1))
        al = lay[sl][..., 3]
        wa = a / 255
        out_a = st + al * (1 - st)
        col = (np.array(INK, np.float32) * st[..., None]) / np.maximum(out_a, 1e-6)[..., None]
        out_a2 = wa + out_a * (1 - wa)
        col = (np.array(PAPER, np.float32) * wa[..., None] + col * (out_a * (1 - wa))[..., None]) / np.maximum(out_a2, 1e-6)[..., None]
        lay[sl][..., :3] = col
        lay[sl][..., 3] = out_a2
        lay[..., 3] *= 255
        top.alpha_composite(Image.fromarray(lay.clip(0, 255).astype(np.uint8), 'RGBA'))


def _max_into(dst, src, x, y):
    """把 src 按左上角 (x, y) 取最大值叠进 dst（越界部分裁掉）。"""
    H_, W_ = dst.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W_, x + src.shape[1]), min(H_, y + src.shape[0])
    if x1 <= x0 or y1 <= y0: return
    np.maximum(dst[y0:y1, x0:x1], src[y0 - y:y1 - y, x0 - x:x1 - x], out=dst[y0:y1, x0:x1])

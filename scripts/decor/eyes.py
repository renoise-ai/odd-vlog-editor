"""物体配包装：卡通眼（手法库 D2 车头、D3 树冠/房子/灯杆）。

D2 车头卡通眼（富士山下 1.100-2.300 的士、moment 4.83 电车、第一批 07 公交）：
  《赛车总动员》式，眼白整块铺满挡风玻璃，上眼睑是深海军蓝、中间向下凸一个 V（皱眉），下眼睑中间拱起一块；
  蓝色虹膜（外圈深、内圈亮、上半被眼睑压暗）+ 黑瞳 + 右上白高光；落拍前是眯眼，拍点前后 3 帧睁开，之后保持。
  贴法：在车框里找挡风玻璃（玻璃和车身明暗不同、四边形轮廓），按四个角平面跟踪、透视贴合，直接画进底片
  （A9 歌曲海报推镜、抠出的士冲出画框时眼睛跟着一起走）。
  眼睛只属于它贴的那一镜：每画一帧就把这块挡风玻璃没画眼睛的原画面登记到 ctx.unpainted（格式见 CarEyes._register），
  把车抠像带进下一镜的轨道（A9）从这里换回原画面，所以不管 D2 的 t1 设到哪，下一镜里的车都不会带眼睛。
D3 树冠大眼睛（旷野 5.933-6.467）：一对白色毛边圆眼 + 居中黑瞳，落拍眨眼（瞳孔换成圆角横条 6 帧）；
  树冠下有路灯/横杆时眼睛放在它正上方，凑成一张脸；夹在前景后面（柱子擦过时先露出一只眼）。
  甜啦啦 13.167 稻草人：spec 写 style: "cartoon" 换成重叠的黑描边大眼 + 小鼻头，旋转模糊 2 帧飞入。
参数取原片逐帧实测（逐帧记录/a5_fuji.md §3.3、§8.3，a6_wild.md §4.4，a1_tianlala.md §4.10，本文件注释里的数是对原片 f45/f49/f51/f54 重新量的）。
"""
import math, os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from common import FPS
import layers
from openers.base import Track, interp_track, paste
from layers import detect_frames as _detect


def _ss(e0, e1, x):
    """smoothstep：x 从 e0 到 e1 平滑地 0→1（抗锯齿边缘）。"""
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def _beat_after(tpl, t_from, t_to):
    """模板拍点里第一个落在 [t_from, t_to] 的拍，没有返回 None。"""
    for b in tpl.get('beats') or []:
        if t_from <= b <= t_to: return b
    return None


# ======================================================================
# D2 车头卡通眼
# ======================================================================

VEHICLES = ['car', 'taxi', 'bus', 'tram', 'train', 'truck', 'van', 'cable car']
VEH_ZH = {'car': '汽车', 'taxi': '的士', 'bus': '公交', 'tram': '电车', 'train': '小火车', 'truck': '卡车', 'van': '面包车', 'cable car': '缆车'}

# 眼睛在挡风玻璃里的版式：u 横向、v 竖向，都是挡风玻璃四边形里的 0-1 坐标（原片 f54 的士挡风玻璃 640×200px 实测）
# 上眼睑下沿：离中线 |u-0.5| 的距离 → v。两边几乎平（0.275），离中线 0.13 以内陡降成 V，V 尖 0.44
LID_SHAPE = [(0.0, 0.44), (0.03, 0.41), (0.07, 0.37), (0.10, 0.345), (0.13, 0.325), (0.20, 0.30), (0.30, 0.285), (0.50, 0.275)]
# 下眼睑上沿：两边 0.935（再往下是雨刮），中间拱起到 0.805
BOT_SHAPE = [(0.0, 0.805), (0.10, 0.83), (0.20, 0.87), (0.30, 0.905), (0.40, 0.93), (0.50, 0.94)]
# 眯眼 → 睁眼（p = 0 → 1）各参数：上眼睑两侧 v、V 深度缩放、下眼睑两侧 v、下眼睑拱起比例、虹膜中心 v、瞳孔横向偏移（虹膜半径）
#   f33-f48 眯眼：可见眼白只剩 v 0.57-0.83，V 尖 0.66，虹膜中心压在 0.70、只露上半段的一截弦，瞳孔偏右；
#   f49 上眼睑 0.41，f50 0.32，f51 0.27 全睁（卡 1.649 拍），之后保持
SQUINT = dict(top=0.57, vdepth=0.55, bot=0.83, bump=0.0, vc=0.70, look=0.25)
OPEN = dict(top=0.275, vdepth=1.0, bot=0.935, bump=1.0, vc=0.565, look=0.04)
OPEN_KEYS = [(-1.5, 0.0), (-0.5, 0.54), (0.5, 0.85), (1.5, 1.0)]      # 相对睁眼拍点的帧（30fps）→ p
IRIS_U = 0.20               # 虹膜中心离中线 0.20 挡风玻璃宽（原片 0.29/0.69，透视偏左 0.01）
IRIS_RX = (0.095, 0.30)     # 虹膜横半径 = min(0.095 宽, 0.30 高)：原片 120×75px（宽的士挡风玻璃被透视压扁）
SQUASH = ((1.0, 0.9), (3.2, 0.6))  # 虹膜竖/横比随挡风玻璃宽高比变：的士斜挡风玻璃 3.2:1 压到 0.6，竖直的方窗（电车、公交）接近圆
SCLERA = (249, 249, 249)    # 眼白（原片 f54 实测 246-250）
LID = (24, 32, 52)          # 眼睑深海军蓝（原片 f54 实测 (23,32,53)-(40,49,70)），盖 85%，留一点玻璃反光
LID_A = 0.85
PUPIL = (4, 4, 10)
# 虹膜按归一化半径 r 的颜色（f54 左眼横剖面：瞳孔到 0.42、亮蓝 0.55-0.75、外圈压暗、0.95 以外和眼白虚化过渡）
IRIS_STOPS = [(0.0, (4, 4, 10)), (0.40, (4, 4, 10)), (0.45, (45, 90, 135)), (0.52, (95, 158, 205)),
              (0.68, (112, 179, 224)), (0.80, (100, 155, 196)), (0.90, (58, 100, 145)), (0.97, (38, 62, 98))]


def _prof(shape, du):
    xs, ys = zip(*shape)
    return np.interp(np.abs(du), xs, ys)


def _lerp(a, b, p): return {k: a[k] + (b[k] - a[k]) * p for k in a}


def windshield_eyes(tw, th, p, seed=3):
    """挡风玻璃贴图（tw×th，宽高比就是挡风玻璃的透视宽高比），p 是睁眼程度 0-1。
    返回 (眼白和虹膜 RGBA, 眼睑压暗的 alpha 0-1)：眼睑不是贴图，是把原玻璃压成深海军蓝，透出一点原来的反光。"""
    st = _lerp(SQUINT, OPEN, p)
    yy, xx = np.mgrid[0:th, 0:tw].astype(np.float32)
    u, v = (xx + 0.5) / tw, (yy + 0.5) / th
    du = u - 0.5
    top = st['top'] + (_prof(LID_SHAPE, du) - 0.275) * st['vdepth']
    bot = st['bot'] - (st['bot'] - _prof(BOT_SHAPE, du) * (OPEN['bot'] / 0.94)) * st['bump']
    px = 1.0 / th                                              # 一个像素在 v 方向的长度，边缘按 1.2 像素抗锯齿
    sclera = _ss(top - px * 0.6, top + px * 1.2, v) * (1 - _ss(bot - px * 1.2, bot + px * 0.6, v))
    # 玻璃轮廓：圆角四边形（上角圆一点），边缘 1 像素柔化
    r = 0.07 * th
    ex = np.minimum(xx + 0.5, tw - xx - 0.5); ey_t = yy + 0.5; ey_b = th - yy - 0.5
    corner = np.where((ex < r) & (ey_t < r), r - np.hypot(r - ex, r - ey_t), np.minimum(ex, np.minimum(ey_t, ey_b)))
    glass = np.clip(corner + 0.5, 0, 1)
    # 眼白：纯白，紧贴上眼睑下沿有一道灰影（眼睑的投影，约 0.07 高），下眼睑边也轻一点
    ao = 1 - 0.16 * np.exp(-np.maximum(v - top, 0) / 0.05) - 0.08 * np.exp(-np.maximum(bot - v, 0) / 0.05)
    col = np.empty((th, tw, 3), np.float32); col[:] = SCLERA; col *= ao[..., None]
    # 虹膜：两只，椭圆（竖向按挡风玻璃宽高比压扁）
    A = tw / th
    rx = min(IRIS_RX[0] * tw, IRIS_RX[1] * th)
    rx = max(rx, min(0.17 * tw, IRIS_RX[1] * th))              # 方窗：虹膜按宽给到 0.17，不至于缩成两个小点
    sq = float(np.interp(A, [SQUASH[0][0], SQUASH[1][0]], [SQUASH[0][1], SQUASH[1][1]]))
    ry = rx * sq
    off = max(IRIS_U, rx / tw + 0.045)
    rng = np.random.default_rng(seed)
    fib_k = rng.integers(36, 52, 3); fib_p = rng.random(3) * 6.28
    rs, cs = zip(*IRIS_STOPS)
    cs = np.array(cs, np.float32)
    for side in (-1, 1):
        cx, cy = (0.5 + side * off) * tw, st['vc'] * th
        nx, ny = (xx + 0.5 - cx) / rx, (yy + 0.5 - cy) / ry
        rr = np.hypot(nx, ny)
        m = rr < 1.12
        if not m.any(): continue
        # 瞳孔看向：眯眼时偏右，睁眼后基本居中略上
        pcx, pcy = st['look'], -0.08
        pr = np.hypot(nx - pcx, ny - pcy)
        # 半径方向的颜色：先按到虹膜中心的距离取色，瞳孔单独按偏移后的距离盖上
        c = np.stack([np.interp(rr, rs, cs[:, i]) for i in range(3)], -1)
        th_ = np.arctan2(ny, nx)
        fib = sum(np.sin(k * th_ + ph) for k, ph in zip(fib_k, fib_p)) / 3        # 放射纹
        c *= (1 + 0.10 * fib * _ss(0.45, 0.6, rr) * (1 - _ss(0.85, 0.95, rr)))[..., None]
        c *= (0.55 + 0.45 * _ss(-0.9, 0.35, ny))[..., None]                        # 上半被上眼睑挡光，压暗
        pupil = 1 - _ss(0.40, 0.45, pr)
        c = c * (1 - pupil[..., None]) + np.array(PUPIL, np.float32) * pupil[..., None]
        # 高光：瞳孔右上一个小白点（虹膜宽的 6%，像素空间里是圆的）
        hx, hy = cx + (pcx + 0.30) * rx, cy + (pcy - 0.42) * ry
        hd = np.hypot(xx + 0.5 - hx, yy + 0.5 - hy) / max(1.0, 0.065 * rx)
        hl = 1 - _ss(0.7, 1.15, hd)
        c = c * (1 - hl[..., None]) + 252 * hl[..., None]
        edge = 1 - _ss(0.95, 1.07, rr)                                             # 虹膜和眼白之间虚化过渡（原片约 8px）
        col = col * (1 - edge[..., None]) + c * edge[..., None]
    a = sclera * glass
    rgba = np.dstack([col.clip(0, 255), a * 255]).astype(np.uint8)
    lid = (1 - sclera) * glass * LID_A
    return Image.fromarray(rgba, 'RGBA'), lid.astype(np.float32)


def _order4(q):
    s = q.sum(1); d = q[:, 0] - q[:, 1]
    return np.float32([q[np.argmin(s)], q[np.argmax(d)], q[np.argmax(s)], q[np.argmin(d)]])


def find_windshield(img, box, all_=False):
    """在车框里找挡风玻璃：玻璃和车身明暗不同，按多个分位数阈值二值化（暗玻璃、亮玻璃都试），
    取凸、填得满、近似四边形、上边接近水平、在车框中上部、横向居中的轮廓；返回 (分数, 四个角[左上 右上 右下 左下]) 或 None；all_ 时返回全部候选。"""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    bw, bh = x1 - x0, y1 - y0
    if bw < 24 or bh < 24: return [] if all_ else None
    g = cv2.bilateralFilter(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY), 7, 40, 7)
    best, allc = None, []
    for inv in (False, True):
        for q_ in (20, 30, 40, 50, 60):
            b = (g > np.percentile(g, 100 - q_)) if inv else (g < np.percentile(g, q_))
            b = b.astype(np.uint8) * 255
            k = max(3, int(bw * 0.02)) | 1
            b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
            b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            cs, _ = cv2.findContours(b, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for c in cs:
                a = cv2.contourArea(c)
                if not 0.03 * bw * bh < a < 0.45 * bw * bh: continue
                hull = cv2.convexHull(c)
                if a / max(1.0, cv2.contourArea(hull)) < 0.8: continue
                peri = cv2.arcLength(hull, True); q = None
                for eps in np.linspace(0.02, 0.1, 9):
                    ap = cv2.approxPolyDP(hull, eps * peri, True)
                    if len(ap) == 4: q = _order4(ap.reshape(4, 2).astype(np.float32)); break
                if q is None: continue
                qa = cv2.contourArea(q)
                rect = a / max(qa, 1.0)
                if rect < 0.75: continue
                w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
                h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
                if not 0.6 < w / max(h, 1.0) < 5: continue
                tv = q[1] - q[0]
                if abs(math.degrees(math.atan2(tv[1], tv[0]))) > 20: continue
                cx, cy = q[:, 0].mean() / bw, q[:, 1].mean() / bh
                if not (0.15 < cx < 0.85 and 0.05 < cy < 0.65): continue
                sc = rect * min(1, qa / (bw * bh) / 0.12) * (1 - abs(cy - 0.32)) * (1 - 0.6 * abs(cx - 0.5)) * min(1, w / (0.4 * bw))
                allc.append((sc, q + np.float32([x0, y0])))
                if best is None or sc > best[0]: best = allc[-1]
    return sorted(allc, key=lambda c: -c[0]) if all_ else best


def _inset(q, f):
    """四边形往里缩 f（占边长比例），白色不压到车窗框和车身上。"""
    c = q.mean(0)
    return c + (q - c) * (1 - f)


def _round_brow_tex(tw, th, t):
    """便签快闪（第一批 07 公交）样式：两个分开的白圆眼球 + 细黑描边 + 黑色大瞳孔 + 红棕粗弯眉，扁平贴纸，放在挡风玻璃上半部，中间眨一次眼。"""
    import overlays as ov
    sz = int(min(0.95 * tw, 1.7 * th))
    img, _ = ov.doodle('cartoon_eyes', t, scale=sz / 240, wobble=False)
    tex = Image.new('RGBA', (tw, th), (0, 0, 0, 0))
    tex.alpha_composite(img, (int(tw / 2 - img.width / 2), int(0.42 * th - img.height * 0.55)))
    return tex


def car_glass_anchor(small, sample):
    """锚点帧（渲染和编排复核共用）：在 small（540 宽分析小图）的 sample 这几帧里认车，从后往前找车框不贴左右上边
    （挡风玻璃完整在画面里）、能找到挡风玻璃的那一帧（车最大、玻璃最清楚）。返回 ((帧号, 四边形, 车), '') 或 (None, 原因)。"""
    det = _detect([small[i] for i in sample], VEHICLES, conf=0.12)
    if det is None: return None, '没装识别环境'

    def glass_at(i, objs):
        """这一帧里车框（最大的两辆）中找到的挡风玻璃：[(四边形, 车)]"""
        vs = [o for o in objs if o['conf'] >= 0.2 and (o['box'][2] - o['box'][0]) * (o['box'][3] - o['box'][1]) > 0.015
              and o['box'][0] > 0.01 and o['box'][2] < 0.99 and o['box'][1] > 0.01]
        vs.sort(key=lambda o: -(o['conf'] ** 0.5) * (o['box'][2] - o['box'][0]) * (o['box'][3] - o['box'][1]))
        out = []
        for o in vs[:2]:
            b = o['box']; hh, ww = small[i].shape[:2]
            ex = 0.03 * (b[2] - b[0])
            got = find_windshield(small[i], [(b[0] - ex) * ww, (b[1] - ex) * hh, (b[2] + ex) * ww, (b[3] + ex) * hh])
            if got and got[0] >= 0.45: out.append((got[1], o))
        return out
    found = {i: glass_at(i, objs) for i, objs in zip(sample, det)}
    anchor = next(((i, *found[i][0]) for i in sorted(found, reverse=True) if found[i]), None)
    if anchor: return anchor, ''
    seen = sorted({o['label'] for objs in det for o in objs if o['conf'] >= 0.2})
    return None, f"画面里有{'、'.join(VEH_ZH.get(l, l) for l in seen)}，但没找到正面朝镜头的挡风玻璃" if seen else '画面里没有车'


class CarEyes(Track):
    """D2：找到正面朝镜头的车，在挡风玻璃上贴整块卡通眼，按四个角平面跟踪；落拍从眯眼睁开。
    spec 可写 open_at（睁眼的秒数，默认取轨道开始 0.4 秒后的第一个拍点）、open: true（全程睁眼）。"""

    def __init__(self, spec, env):
        super().__init__(spec, env)
        self.tpl = env['tpl']

    def slot_ready(self, ctx, rel):
        if rel != 0: return
        n, W_, H_ = ctx.n, self.w, self.h
        ts = ctx.s['t0']
        k0 = max(0, min(n - 1, int(round((self.t0 - ts) * FPS))))
        k1 = max(k0 + 1, min(n, int(round((self.t1 - ts) * FPS))))
        # 分析用 540 宽的小图
        sa = 540 / W_
        small = [cv2.resize(f, (540, int(round(H_ * sa))), interpolation=cv2.INTER_AREA) for f in ctx.frames[k0:k1]]
        m = len(small)
        sample = sorted(set([0, m - 1] + list(range(0, m, 6))))
        anchor, why = car_glass_anchor(small, sample)
        if anchor is None:
            print(f'包装 D2 车头卡通眼：{why}，{"跳过" if why == "没装识别环境" else "不画"}', flush=True); return
        ia, qa, veh = anchor
        # 逐帧重新找挡风玻璃：在上一帧玻璃周围的区域里找，和上一帧重合度最高、大小相近的才算同一块（从锚点往两边推）
        def iou(a, b):
            ra, rb = cv2.boundingRect(np.int32(a)), cv2.boundingRect(np.int32(b))
            ix = max(0, min(ra[0] + ra[2], rb[0] + rb[2]) - max(ra[0], rb[0])); iy = max(0, min(ra[1] + ra[3], rb[1] + rb[3]) - max(ra[1], rb[1]))
            return ix * iy / max(1.0, ra[2] * ra[3] + rb[2] * rb[3] - ix * iy)
        per = [None] * m; per[ia] = qa
        for order in (range(ia + 1, m), range(ia - 1, -1, -1)):
            prev = qa
            for i in order:
                x0_, y0_ = prev.min(0); x1_, y1_ = prev.max(0); w_, h_ = x1_ - x0_, y1_ - y0_
                cands = find_windshield(small[i], [x0_ - w_, y0_ - 0.6 * h_, x1_ + w_, y1_ + 1.6 * h_], all_=True)
                cands = [c[1] for c in cands if c[0] >= 0.3 and 0.75 < cv2.contourArea(c[1]) / max(1.0, cv2.contourArea(prev)) < 1.33]
                if cands:
                    best = max(cands, key=lambda c: iou(c, prev))
                    if iou(best, prev) > 0.55: per[i] = best; prev = best
        # 找不到的帧：中间的按前后两帧插值；两头的用车头正面平面跟踪（挡风玻璃往下延到车框底，车身、车牌、车灯和玻璃一起动）接出去
        known = [i for i in range(m) if per[i] is not None]
        quads = [None] * m
        for i in range(m):
            if per[i] is not None: quads[i] = per[i]; continue
            lo = max([k for k in known if k < i], default=None); hi = min([k for k in known if k > i], default=None)
            if lo is not None and hi is not None:
                u = (i - lo) / (hi - lo); quads[i] = per[lo] * (1 - u) + per[hi] * u
        hh, ww = small[0].shape[:2]
        for edge, run in ((known[0], range(known[0] - 1, -1, -1)), (known[-1], range(known[-1] + 1, m))):
            run = list(run)
            if not run: continue
            q_ = per[edge]; down = (q_[3] - q_[0] + q_[2] - q_[1]) / 2
            ext = float(np.clip(veh['box'][3] * hh - max(q_[2][1], q_[3][1]), 0, 1.3 * down[1]) / max(1.0, down[1]))
            face = np.float32([q_[0], q_[1], q_[2] + down * ext, q_[3] + down * ext])
            seq = [small[edge]] + [small[i] for i in run]
            tr = layers.plane_track(seq, face, 0)
            for i, f_ in zip(run, tr[1:]):
                quads[i] = cv2.perspectiveTransform(q_.reshape(-1, 1, 2), cv2.getPerspectiveTransform(face, np.float32(f_))).reshape(4, 2)
        quads = [_inset(np.float32(q), 0.04) for q in quads]
        # 跟丢保护：四边形面积一帧内突变超过 35%、或者跑出画面一半，从那一帧往外不画
        area = [cv2.contourArea(q) for q in quads]
        ok = [True] * m
        for rng_ in (range(ia + 1, m), range(ia - 1, -1, -1)):
            bad = False
            for i in rng_:
                j = i - 1 if i > ia else i + 1
                inside = np.mean((quads[i][:, 0] > -0.1 * ww) & (quads[i][:, 0] < 1.1 * ww) & (quads[i][:, 1] > -0.1 * hh) & (quads[i][:, 1] < 1.1 * hh))
                if bad or not (0.74 < area[i] / max(1.0, area[j]) < 1.35) or inside < 0.75: bad = True
                ok[i] = not bad
        # 逐帧找的角点有 1-2 像素抖动：每个角在前后 3 帧里拟合二次曲线取当前值（车加速靠近的弧线保留，抖动去掉）
        qs = np.array(quads); sm = qs.copy(); idx = np.arange(m)
        for i in range(m):
            lo, hi = max(0, i - 3), min(m, i + 4)
            if hi - lo < 4: continue
            for c in range(4):
                for d in range(2):
                    sm[i, c, d] = np.polyval(np.polyfit(idx[lo:hi], qs[lo:hi, c, d], 2), i)
        quads = [q / sa for q in sm]
        # 睁眼拍点
        if self.spec.get('open'): ob = None
        else:
            ob = self.spec.get('open_at') or _beat_after(self.tpl, self.t0 + 0.4, min(self.t1, ctx.s['t1']) - 0.15)
        # 贴图按锚点帧挡风玻璃的透视宽高画（大小固定，平面跟踪负责缩放）
        qn = quads[ia]
        qw = (np.linalg.norm(qn[1] - qn[0]) + np.linalg.norm(qn[2] - qn[3])) / 2
        qh = (np.linalg.norm(qn[3] - qn[0]) + np.linalg.norm(qn[2] - qn[1])) / 2
        big = max(np.linalg.norm(q[1] - q[0]) for q in quads)
        tw = int(np.clip(big * 1.3, 120, 1400)); th = max(24, int(tw * qh / max(qw, 1)))
        cache = {}
        drawn = 0
        for i in range(m):
            if not ok[i]: continue
            k = k0 + i
            t = ts + k / FPS
            p = 1.0 if ob is None else float(interp_track(OPEN_KEYS, (t - ob) * FPS))
            if self.spec.get('style') == 'round_brow':
                tex, lid = _round_brow_tex(tw, th, t - self.t0), np.zeros((th, tw), np.float32)
            else:
                key = round(p, 2)
                if key not in cache: cache[key] = windshield_eyes(tw, th, key)
                tex, lid = cache[key]
            src = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
            Hm = cv2.getPerspectiveTransform(src, np.float32(quads[i]))
            ov = cv2.warpPerspective(np.array(tex), Hm, (W_, H_), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            la = cv2.warpPerspective(lid, Hm, (W_, H_), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            x_, y_, bw_, bh_ = cv2.boundingRect(np.int32(quads[i]))
            x0_, y0_ = max(0, x_ - 2), max(0, y_ - 2); x1_, y1_ = min(W_, x_ + bw_ + 3), min(H_, y_ + bh_ + 3)
            if x1_ <= x0_ or y1_ <= y0_: continue
            self._register(ctx, k, (x0_, y0_, x1_, y1_), np.maximum(la[y0_:y1_, x0_:x1_], ov[y0_:y1_, x0_:x1_, 3] / 255))
            f = ctx.frames[k][y0_:y1_, x0_:x1_].astype(np.float32)
            la_ = la[y0_:y1_, x0_:x1_, None]
            f = f * (1 - la_) + np.array(LID, np.float32) * la_                       # 眼睑：把玻璃压成深海军蓝
            o = ov[y0_:y1_, x0_:x1_].astype(np.float32); oa = o[..., 3:4] / 255
            f = f * (1 - oa) + o[..., :3] * oa
            ctx.frames[k][y0_:y1_, x0_:x1_] = f.clip(0, 255).astype(np.uint8)
            drawn += 1
        gw = (qa[:, 0].max() - qa[:, 0].min()) / 540
        tail = f"，{ob:.2f}s 拍点睁眼" if ob is not None else '，全程睁眼'
        lost = m - sum(ok)
        print(f"包装 D2 车头卡通眼：{VEH_ZH.get(veh['label'], veh['label'])}挡风玻璃（第 {k0 + ia} 帧宽 {gw:.0%} 画宽），逐帧找到 {len(known)}/{m} 帧、"
              f"其余插值或车头平面跟踪，画了 {drawn} 帧{f'（跟丢 {lost} 帧不画）' if lost else ''}{tail}", flush=True)

    @staticmethod
    def _register(ctx, k, box, mask):
        """画眼睛之前登记这一帧的原画面：ctx.unpainted[k] 是列表，每项
        dict(box=(x0, y0, x1, y1) 整幅坐标, clean=没画之前的 uint8 RGB 小块, mask=画过的范围 0-1 float32 小块,
             mat=登记时这一帧的运镜矩阵 2×3（ctx.mats 为 None 时是 None）)。
        之后谁要把这一帧的画面带出这一镜（A9 把车抠像带进下一镜），按「现在的运镜矩阵 × 登记时矩阵的逆」把小块变换过去盖回原画面
        （A9 收框推近会在 D2 之后改 ctx.mats 和底片）。只存挡风玻璃那一小块，不存整幅。"""
        x0, y0, x1, y1 = box
        if not hasattr(ctx, 'unpainted'): ctx.unpainted = {}
        mat = None if ctx.mats is None else np.float64(ctx.mats[min(k, len(ctx.mats) - 1)])
        ctx.unpainted.setdefault(k, []).append(dict(box=box, clean=ctx.frames[k][y0:y1, x0:x1].copy(), mask=np.float32(mask), mat=mat))

# ======================================================================
# D3 树冠/房子/灯杆大眼睛
# ======================================================================

SOFT_D = 0.10               # 眼睛直径 / 画宽（旷野 f360 实测 93px / 卡宽 924）
SOFT_D_CROWN = 0.18         # 按树冠宽归一化：原片树冠约 0.55 画宽，眼睛 0.10 画宽
SOFT_D_CLAMP = (0.06, 0.10)
SOFT_GAP = 1.64             # 两眼中心距 / 眼睛直径（原片 152px / 93px）
SOFT_PUPIL = 0.54           # 黑瞳直径 / 眼睛直径（原片约 50px / 93px）
SOFT_BAR = (0.50, 0.15)     # 闭眼横条 宽、高 / 眼睛直径（原片约 45×14px）
SOFT_WHITE, SOFT_INK = (246, 246, 248), (22, 18, 40)
BLINK = (-2, 3)             # 闭眼帧（相对拍点，30fps）：原片 60fps 的 f362-f374，闭眼中点在拍点后 1 帧
LAMP_MOUTH = 2.6            # 树冠下有路灯头：眼睛中心在灯头顶上 2.6 个眼睛直径（灯当嘴，原片 f360）


def _rough_disc(d, R, cx, cy, rough, seed, fill, k):
    """毛边圆：半径按角度带一圈细碎起伏（原片眼白和瞳孔边缘都是毛糙的柔边）。"""
    rng = np.random.default_rng(seed)
    n = 160
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = R * (1 + rough * (rng.random(n) - 0.5) + 0.5 * rough * np.sin(th * 7 + rng.random() * 6))
    d.polygon([(cx + r_ * math.cos(t_), cy + r_ * math.sin(t_)) for r_, t_ in zip(rr, th)], fill=fill)


def soft_eye(D, closed=False, seed=0, look=(0.0, 0.0)):
    """一只白色毛边圆眼（D 像素直径）：白底 + 居中黑瞳（闭眼时换成圆角横条），整体 0.6 像素柔化。"""
    S = int(D * 1.2) + 4
    def fn(d, im, k):
        c = S * k / 2
        _rough_disc(d, D * k / 2, c, c, 0.045, seed, SOFT_WHITE + (255,), k)
        if closed:
            bw, bh = SOFT_BAR[0] * D * k, SOFT_BAR[1] * D * k
            d.rounded_rectangle([c - bw / 2, c - bh / 2, c + bw / 2, c + bh / 2], radius=bh / 2, fill=SOFT_INK + (255,))
        else:
            _rough_disc(d, SOFT_PUPIL * D * k / 2, c + look[0] * D * k, c + look[1] * D * k, 0.06, seed + 7, SOFT_INK + (255,), k)
    import props
    im = props._ss(fn, S, S, 3)
    return im.filter(ImageFilter.GaussianBlur(max(0.4, D / 160)))


def _foliage(img):
    """树叶蒙版：黄绿到青绿（含秋天的黄叶），够饱和、有细碎纹理（排除平整的绿墙、草坪远景的大色块）。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s_, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    var = cv2.GaussianBlur(g * g, (0, 0), 3) - cv2.GaussianBlur(g, (0, 0), 3) ** 2
    m = ((h >= 18) & (h <= 95) & (s_ >= 45) & (v >= 35) & (var > 40)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def _sky(img):
    """天空：偏蓝或很亮、几乎没有纹理。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    var = cv2.GaussianBlur(g * g, (0, 0), 3) - cv2.GaussianBlur(g, (0, 0), 3) ** 2
    h, v = hsv[..., 0].astype(int), hsv[..., 2].astype(int)
    return (((h >= 90) & (h <= 130)) | (v > 200)) & (var < 25)


def find_crown(img):
    """找树冠：树叶连通块里，上沿大多挨着天空（树冠顶是天，不是远山和草地）、不贴画面底边、在画面上 70% 的那块。
    返回 (分数, 外接框 x0 y0 x1 y1 像素, 树叶蒙版) 或 None。"""
    H, W = img.shape[:2]
    fol = _foliage(img); sky = _sky(img)
    n, lab, st, _ = cv2.connectedComponentsWithStats((fol > 0).astype(np.uint8), 8)
    best = None
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 0.03 * W * H or y + h > 0.97 * H and y > 0.5 * H: continue
        blob = lab == i
        cols = np.where(blob.any(0))[0]
        tops = np.argmax(blob[:, cols], axis=0)
        skyfrac = float(np.mean(np.any([sky[np.clip(tops - d, 0, H - 1), cols] for d in (H // 60, H // 30, H // 20)], axis=0)))
        cy = (y + h / 2) / H
        if skyfrac < 0.35 or cy > 0.7: continue
        sc = skyfrac * math.sqrt(a / (W * H)) * (1 - 0.5 * max(0, cy - 0.35))
        if best is None or sc > best[0]: best = (sc, (x, y, x + w, y + h), blob)
    return best


def place_tree_eyes(small):
    """在分析小图（540 宽）上定眼睛（渲染和编排复核共用）：返回 (中心 x, y, 直径 D, 说明) 或 None。"""
    H, W = small.shape[:2]
    crown = find_crown(small)
    det = _detect([small], ['street lamp', 'lamp', 'house', 'building', 'traffic light'], conf=0.15) or [[]]
    objs = det[0]
    if crown:
        _, (x0, y0, x1, y1), blob = crown
        D = float(np.clip(SOFT_D_CROWN * (x1 - x0), SOFT_D_CLAMP[0] * W, SOFT_D_CLAMP[1] * W))
        fol = blob.astype(np.float32)
        # 路灯头在树冠下半截、横向在树冠里：灯当嘴，眼睛放它正上方
        lamps = [o for o in objs if o['label'] in ('street lamp', 'lamp') and (o['box'][2] - o['box'][0]) < 0.15
                 and x0 < (o['box'][0] + o['box'][2]) / 2 * W < x1 and y0 + 0.3 * (y1 - y0) < o['box'][1] * H < y1 + 0.1 * H]
        # 两只眼都要落在树叶上（避开前景柱子、天空缺口），在树冠上半截里打分找位置
        disc = np.zeros((int(D * 1.9) | 1,) * 2, np.float32); cv2.circle(disc, (disc.shape[0] // 2,) * 2, int(D * 0.9), 1, -1)   # 眼睛外再留半个眼的树叶
        cover = cv2.filter2D(fol, -1, disc / disc.sum())
        g = SOFT_GAP * D / 2
        best = None
        for cy in np.linspace(y0 + 0.9 * D, y0 + 0.55 * (y1 - y0), 12):
            for cx in np.linspace(x0 + g + D / 2, x1 - g - D / 2, 20):
                yi, xl, xr = int(cy), int(cx - g), int(cx + g)
                if not (0 <= yi < H and 0 <= xl < W and 0 <= xr < W): continue
                c = min(cover[yi, xl], cover[yi, xr])
                sc = c - 0.25 * (cy - y0) / max(1, y1 - y0) - 0.15 * abs(cx - (x0 + x1) / 2) / max(1, x1 - x0)
                for o in lamps[:1]:
                    lx, ly = (o['box'][0] + o['box'][2]) / 2 * W, o['box'][1] * H - LAMP_MOUTH * D
                    sc -= 0.6 * math.hypot(cx - lx, cy - ly) / max(1, x1 - x0)
                if best is None or sc > best[0]: best = (sc, cx, cy, c)
        if best and best[3] > 0.85:
            mouth = any(abs(best[1] - (o['box'][0] + o['box'][2]) / 2 * W) < 1.5 * D for o in lamps[:1])
            return best[1], best[2], D, '树冠' + ('，下面的路灯当嘴' if mouth else '')
    for o in sorted(objs, key=lambda o: -o['conf']):
        b = o['box']; bw = (b[2] - b[0]) * W
        if o['label'] in ('house', 'building') and 0.15 < b[2] - b[0] < 0.8 and b[1] > 0.02:
            D = float(np.clip(0.2 * bw, SOFT_D_CLAMP[0] * W, SOFT_D_CLAMP[1] * W))
            return (b[0] + b[2]) / 2 * W, b[1] * H + 0.35 * (b[3] - b[1]) * H, D, '房子墙面'
        if o['label'] in ('street lamp', 'lamp', 'traffic light') and b[1] > 0.05 and bw > 0.04 * W:
            D = float(np.clip(0.55 * bw, SOFT_D_CLAMP[0] * W, SOFT_D_CLAMP[1] * W))
            return (b[0] + b[2]) / 2 * W, b[1] * H - 0.7 * D, D, '灯头'
    return None


class TreeEyes(Track):
    """D3：在树冠（找不到就退到房子墙面、路灯头）上贴一对白色毛边大眼，落拍眨眼；夹在前景后面。
    spec 可写 blink_at（秒的列表，默认取轨道里每隔 ≥1.2 秒的拍点）。"""
    NEEDS = {0: {'fg': {'labels': ['pillar', 'tree trunk', 'pole', 'person', 'street lamp']}}}

    def __init__(self, spec, env):
        super().__init__(spec, env)
        self.tpl = env['tpl']
        self.path = None

    @staticmethod
    def _place(_self, small):
        return place_tree_eyes(small)

    def slot_ready(self, ctx, rel):
        if rel != 0: return
        n, W_, H_ = ctx.n, self.w, self.h
        ts = ctx.s['t0']
        k0 = max(0, min(n - 1, int(round((self.t0 - ts) * FPS))))
        k1 = max(k0 + 1, min(n, int(round((self.t1 - ts) * FPS))))
        sa = 540 / W_
        small = [cv2.resize(f, (540, int(round(H_ * sa))), interpolation=cv2.INTER_AREA) for f in ctx.frames[k0:k1]]
        got = place_tree_eyes(small[0])
        if got is None:
            print('包装 D3 树冠大眼睛：画面里没有能凑成脸的树冠、房子墙面或路灯头，不画', flush=True); return
        cx, cy, D, why = got
        # 平面跟踪眼睛周围一块（4D × 2.5D），取中心位移和缩放
        g = SOFT_GAP * D / 2 + D
        quad = np.float32([[cx - g, cy - 1.25 * D], [cx + g, cy - 1.25 * D], [cx + g, cy + 1.25 * D], [cx - g, cy + 1.25 * D]])
        qs = layers.plane_track(small, quad, 0)
        w0 = np.linalg.norm(quad[1] - quad[0])
        self.path = {k0 + i: (float(np.mean(q[:, 0])) / sa, float(np.mean(q[:, 1])) / sa,
                              D / sa * float(np.linalg.norm(np.float32(q[1]) - np.float32(q[0])) / w0)) for i, q in enumerate(qs)}
        # 眨眼拍点
        bl = self.spec.get('blink_at')
        if bl is None:
            bl, last = [], -9.0
            for b in self.tpl.get('beats') or []:
                if self.t0 + 0.12 <= b <= self.t1 - 0.1 and b - last >= 1.2: bl.append(b); last = b
        self.blinks = bl
        self.pop = (self.t0 - ts) > 0.05                      # 镜头中途出现：2 帧弹出；切镜同时出现：原片那样直接在
        self.k0 = k0
        self.eyes = {}
        print(f"包装 D3 树冠大眼睛：贴在{why}（眼睛直径 {D / 540:.0%} 画宽），平面跟踪 {len(qs)} 帧，"
              f"{'、'.join(f'{b:.2f}s' for b in bl) or '无'} 拍点眨眼", flush=True)

    def draw(self, ctx, rel, k, t, top, behind):
        if rel != 0 or not self.path or k not in self.path: return
        cx, cy, D = self.path[k]
        closed = any(BLINK[0] <= (t - b) * FPS <= BLINK[1] for b in self.blinks)
        s = 1.0
        if self.pop:
            s = interp_track([(0, 0.55), (1, 1.08), (2, 1.0)], k - self.k0)
        Dk = max(6, int(round(D * s)))
        key = (Dk, closed)
        if key not in self.eyes:
            self.eyes[key] = (soft_eye(Dk, closed, seed=1), soft_eye(Dk, closed, seed=2))
        L, R = self.eyes[key]
        g = SOFT_GAP * D * s / 2
        # 前景（柱子、人）挡住的时候夹在它后面；眼睛本身落在前景上（树被认成前景）就画在最上层
        fg = ctx.mask('fg', k)
        dst = behind
        if fg is not None:
            yi, xi = int(np.clip(cy, 0, self.h - 1)), int(np.clip(cx, 0, self.w - 1))
            if fg[yi, int(np.clip(cx - g, 0, self.w - 1))] > 0.5 and fg[yi, int(np.clip(cx + g, 0, self.w - 1))] > 0.5: dst = top
        paste(dst, L, (cx - g, cy)); paste(dst, R, (cx + g, cy))


REGISTRY = {'D2': CarEyes, 'D3': TreeEyes}
NAMES = {'D2': '车头卡通眼', 'D3': '树冠大眼睛'}


# ======================================================================
# 编排复核：渲染同款的「这一镜画不画得出来」
# ======================================================================
def feasible(frames, spec, tpl=None):
    """D2 / D3 在这段素材上画不画得出来，和渲染时 slot_ready 走同一套判断（car_glass_anchor → find_windshield、place_tree_eyes）。
      frames：这条轨道 [t0, t1] 时间段里的帧，按时间顺序，RGB uint8，任意分辨率，张数不限（第一张 = t0）；
              D2 渲染时每 6 帧（0.2 秒）取一帧找车，这里把给的每一张都当取样帧，建议按 5 帧/秒左右给；D3 只看第一张；
      spec：轨道参数，至少有 id（D2 / D3）；tpl 不用（和 surfaces.feasible 同一个签名）。
    返回 (能不能画, 原因)。没装识别环境：D2 判不行（渲染时也会跳过），D3 只用树冠颜色判断（渲染时同样只剩树冠）。"""
    if not frames: return False, '没有帧'
    small = [cv2.resize(f, (540, int(round(f.shape[0] * 540 / f.shape[1]))), interpolation=cv2.INTER_AREA) for f in frames]
    if spec.get('id') == 'D2':
        anchor, why = car_glass_anchor(small, list(range(len(small))))
        if anchor is None: return False, why
        q = anchor[1]
        return True, f"{VEH_ZH.get(anchor[2]['label'], anchor[2]['label'])}挡风玻璃宽 {(q[:, 0].max() - q[:, 0].min()) / 540:.0%} 画宽"
    if spec.get('id') == 'D3':
        got = place_tree_eyes(small[0])
        if got is None: return False, '画面里没有能凑成脸的树冠、房子墙面或路灯头'
        return True, f'眼睛贴在{got[3]}（直径 {got[2] / 540:.0%} 画宽）'
    return True, f"{spec.get('id')} 不归这个模块判断"

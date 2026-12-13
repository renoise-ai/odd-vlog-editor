"""转场库：每个转场是一个函数，跨两个镜头位改画面（上一镜的尾巴、下一镜的开头）。

调用方式：render.py 在两个相邻镜头位都解码好之后，按计划里的 transitions（或模板 slot.trans_in）调用
    apply(spec, prev, nxt)
prev / nxt 是 SlotCtx：frames（加好运镜的画面列表，可原地改）、pre / post（镜头位前后多解出来的余量帧）、
mask(name, k) 取第 k 帧的蒙版（0-1，已套运镜；k 超过镜头位长度时取 post 余量帧的蒙版）、fg_extra（贴进来的主体，算前景）、w / h。
NEEDS 声明每个转场要哪些蒙版，HANDLES 声明要多解几帧余量；识别环境没装、没抠到主体或抠到的不像主体（见 mask_issue）时自动退回 FALLBACK。
编号和逐帧参数对应 references/techniques.md（参数取自 ODD 原片逐帧测量，按 30fps、1080 宽换算）。
"""
import math
import cv2
import numpy as np


def ease_out(x): return 1 - (1 - min(max(x, 0), 1)) ** 3
def ease_in(x): x = min(max(x, 0), 1); return x * x * x
def ease_in_out(x): x = min(max(x, 0), 1); return 3 * x * x - 2 * x * x * x


def _S(ctx): return ctx.w / 1080


def _mix(a, b, t):
    return (a.astype(np.float32) * (1 - t) + np.asarray(b, np.float32) * t).clip(0, 255).astype(np.uint8)


def _aff(cx, cy, sx=1.0, sy=None, rot=0.0, dx=0.0, dy=0.0):
    """以 (cx, cy) 为中心缩放（sx, sy）、顺时针旋转 rot 度、再平移 (dx, dy) 的 2x3 矩阵。"""
    sy = sx if sy is None else sy
    r = math.radians(rot)
    c, s = math.cos(r), math.sin(r)
    M = np.array([[c * sx, -s * sy], [s * sx, c * sy]], np.float32)
    t = np.array([cx + dx, cy + dy], np.float32) - M @ np.array([cx, cy], np.float32)
    return np.hstack([M, t[:, None]])


def _paste(dst, src, m, A=None, alpha=1.0, ctx=None, k=None, fg=True):
    """把 src 里蒙版 m（0-1）盖住的像素按矩阵 A 变换后贴到 dst 上。
    给了 ctx 和 k 时，贴上去的区域记成这一帧的额外前景，夹在前景后面的字和贴纸也会被它挡住。"""
    h, w = dst.shape[:2]
    if A is not None:
        src = cv2.warpAffine(src, A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        m = cv2.warpAffine(m, A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    m2 = m * alpha
    if ctx is not None and fg:
        ctx.fg_extra[k] = np.maximum(ctx.fg_extra.get(k, 0), m2)
    m3 = m2[..., None]
    return (dst.astype(np.float32) * (1 - m3) + src.astype(np.float32) * m3).astype(np.uint8)


def _centroid(m):
    ys, xs = np.nonzero(m > 0.5)
    return (float(xs.mean()), float(ys.mean())) if len(xs) else None


def _bbox(m):
    ys, xs = np.nonzero(m > 0.5)
    if not len(xs): return None
    return xs.min(), ys.min(), xs.max(), ys.max()


def _subject(ctx, k, name='subject', min_area=0.004):
    """第 k 帧的主体（画面, 蒙版）；k 可以超出镜头位用余量帧。没抠到返回 None。"""
    m = ctx.mask(name, k)
    if m is None or m.mean() < min_area: return None
    f = ctx.frames[k] if k < len(ctx.frames) else ctx.post[min(k - len(ctx.frames), len(ctx.post) - 1)]
    return f, m


# ---------- 抠图质检 ----------
# 识别给的「主体」蒙版不一定真是主体：第一人称的裤腿、连着路面的影子、整台车架连人、画角里的半截胳膊、远处一辆小车……
# 贴到别的画面上就成了一块说不清是什么的色块。要抠图的转场和特效用蒙版之前先过这一关，不合格就退回简单版本，日志写明原因。
# 判据全部用代码量：面积、最大连通块占比、实心度（面积 / 凸包面积）、贴了几条画边、轮廓里有多少是画面边、前后帧面积稳不稳。
QC = dict(min_area=0.02,      # 小于画面 2%：抠出来看不清是什么
          max_area=0.5,       # 大于一半画面：连着背景或干脆是整片背景
          min_share=0.6,      # 最大一块不到 60%：碎成几块（多个物体、前景切碎）
          min_solid=0.35,     # 实心度太低：枝枝杈杈的一团（车架、栏杆连着人）
          max_edges=1,        # 贴着相邻两条画边（每条 >10% 边长，卡在画角）或三条以上：画角里的半截身体、连着地面墙面的一块；
                              # 只贴左右（或上下）两条对边的不算：猫狗、人的近景本来就横跨画面
          max_cut=0.4,        # 轮廓里超过 40% 是画面边：大半截在画外
          min_depth=0.3,      # 从贴着的画边往画里伸进来的平均深度 / 贴边长度：太浅就是画边上的一条
          max_swing=2.0,      # 前后帧面积差 2 倍以上，而且忽大忽小或贴着画边（不是推镜那种整个在画里一路变大）：在画边进进出出（走路时的裤腿、伸进来又缩回去的手）
          min_rect=0.0)       # 占最小外接矩形的比例下限，只有要平面物体的手法才设
# 各手法对主体的额外要求，对应 techniques.md B 表的「前提」；计划里同名参数可再覆盖
QC_BY = {'B13': dict(min_area=0.08),     # 前景保留：手持物或占画面大的主体，远处小物体不算前景
         'B17': dict(min_area=0.12),     # 全息闯入：原片闯入的是占画面一大块的近景（手 + 杯），远处小人抠出来看不清
         'B21': dict(min_rect=0.7)}      # 推近翻转带入：海报、杂志这类平面物体，轮廓接近四边形


def mask_issue(m, q=None, areas=None):
    """一张蒙版（0-1 或 0-255，画面尺寸）像不像一个能单独抠出来贴走的主体：合格返回 None，否则返回原因。
    areas 是同一物体逐帧的面积占比（看跟得稳不稳），没有就不查。"""
    q = dict(QC, **(q or {}))
    if m is None: return '没抠到主体'
    thr = 127 if m.dtype == np.uint8 else 0.5
    h0, w0 = m.shape[:2]
    b = cv2.resize((m > thr).astype(np.uint8), (270, max(2, int(round(270 * h0 / w0)))), interpolation=cv2.INTER_NEAREST)
    if not b.any(): return '没抠到主体'
    hh, ww = b.shape
    a = float(b.mean())
    if a < q['min_area']: return f'主体太小（占画面 {a:.0%}）'
    if a > q['max_area']: return f'抠到的占画面 {a:.0%}，连着背景'
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
    ib = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    share = st[ib, cv2.CC_STAT_AREA] / b.sum()
    if share < q['min_share']: return f'蒙版碎成几块（最大一块只占 {share:.0%}）'
    cnt, _ = cv2.findContours((lab == ib).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnt, key=cv2.contourArea)
    solid = st[ib, cv2.CC_STAT_AREA] / max(1.0, cv2.contourArea(cv2.convexHull(c)))
    if solid < q['min_solid']: return f'轮廓松散不成形（实心度 {solid:.2f}）'
    e = [b[:2].max(0).mean(), b[-2:].max(0).mean(), b[:, :2].max(1).mean(), b[:, -2:].max(1).mean()]   # 上下左右各被占了多长
    touched = {i for i, x in enumerate(e) if x > 0.1}
    if len(touched) > q['max_edges'] and touched not in ({0, 1}, {2, 3}): return '卡在画角、贴着两条以上画边被裁掉'
    cut = ((e[0] + e[1]) * ww + (e[2] + e[3]) * hh) / max(1.0, cv2.arcLength(c, True))
    if cut > q['max_cut']: return f'轮廓 {cut:.0%} 是画面边，大半截在画外'
    side = int(np.argmax(e))
    if e[side] > 0.1:
        # 贴着的那条边被占了多长、主体从这条边往画里平均伸进来多深（面积 / 贴边长度）：不到贴边长度的 30%，就是画边上的一条（站在画边的半条腿、柱子）
        touch = e[side] * (ww if side < 2 else hh)
        if st[ib, cv2.CC_STAT_AREA] / touch < q['min_depth'] * touch: return '只是贴着画边的一条，主体大半在画外'
    if q['min_rect']:
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        rect = st[ib, cv2.CC_STAT_AREA] / max(1.0, rw * rh)
        if rect < q['min_rect']: return f'不是平面物体（只占外接矩形 {rect:.0%}）'
    if areas is not None and len(areas) > 4:
        ar = np.array([np.median(areas[max(0, i - 2):i + 3]) for i in range(len(areas))])     # 先滤掉单帧抖动
        lo, hi = float(ar.min()), float(ar.max())
        if hi >= q['min_area'] and lo < 0.003: return '中途跟丢了'
        swing = float(np.abs(np.diff(ar)).sum()) / max(hi - lo, 1e-6)    # 1 = 一路单向变化（推镜、走近），2 以上 = 变大又变小
        # 整个在画里的主体一路变大是推镜、走近，正常；贴着画边一路变大是正从画外进来，这一帧只露出一截
        if hi > q['max_swing'] * max(lo, 1e-4) and (swing > 1.5 or max(e) > 0.05):
            return f'前后帧面积在 {lo:.0%}-{hi:.0%} 之间变，在画边进进出出'
    return None


def subject_issue(ctx, k, name='subject', **q):
    """镜头位第 k 帧的主体蒙版（已套运镜，贴到画面上的就是它）合不合格；逐帧面积取这个镜头位抠到的全部帧（含余量帧）。"""
    arr = (getattr(ctx, 'masks', None) or {}).get(name)
    areas = (arr[:, ::8, ::8] > 127).mean(axis=(1, 2)) if arr is not None else None
    return mask_issue(ctx.mask(name, k), q, areas)


def _good_subject(ctx, k):
    """当落点用的主体（飞进去、翻转落到它身上）：不合格就当没有，走画面里的默认落点。"""
    return _subject(ctx, k) if subject_issue(ctx, k) is None else None


def _rainbow_edge(m, width, t=0.0):
    """沿蒙版边缘一圈镭射彩虹描边（青、粉、黄渐变，随时间流动），返回 (rgb, alpha)。"""
    mb = (m > 0.5).astype(np.uint8)
    k = max(3, int(width) | 1)
    ring = cv2.dilate(mb, np.ones((k, k), np.uint8)) - cv2.erode(mb, np.ones((3, 3), np.uint8))
    h, w = m.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    hue = ((xx + yy) / (w + h) * 2.0 + t * 1.5) % 1.0
    hsv = np.stack([hue * 180, np.full_like(hue, 160), np.full_like(hue, 255)], -1).astype(np.uint8)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    a = cv2.GaussianBlur(ring.astype(np.float32), (0, 0), 1.0)
    return rgb, a


def _holo(h, w, t, seed=0):
    """全息镭射液体纹理：低频噪声流动，映射到青绿、紫、黄、白大色块。"""
    rng = np.random.default_rng(seed)
    base = rng.random((6, 5)).astype(np.float32)
    n = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    v = (n * 1.6 + yy * 0.8 + t * 0.9) % 1.0
    pal = np.array([[60, 230, 210], [170, 90, 240], [250, 220, 90], [250, 250, 255], [60, 230, 210]], np.float32)
    idx = v * 4
    i0 = np.floor(idx).astype(int); f = (idx - i0)[..., None]
    return (pal[i0] * (1 - f) + pal[np.minimum(i0 + 1, 4)] * f).astype(np.uint8)


def _torn_sticker(src, rect_mask, border, seed=0):
    """撕纸白边贴纸：蒙版外扩出一圈不规则白边（边缘锯齿随机、带灰色毛边），返回 (rgb, alpha) 整幅。"""
    rng = np.random.default_rng(seed)
    mb = (rect_mask > 0.5).astype(np.uint8)
    k = max(3, int(border * 2) | 1)
    outer = cv2.dilate(mb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    h, w = mb.shape
    noise = cv2.resize(rng.random((max(2, h // 12), max(2, w // 12))).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    dist = cv2.distanceTransform(1 - mb, cv2.DIST_L2, 3)
    outer = (outer > 0) & (dist < border * (0.55 + 0.9 * noise))
    a = np.maximum(outer.astype(np.float32), mb.astype(np.float32))
    paper = np.empty((h, w, 3), np.float32); paper[:] = (240, 240, 236)
    edge = (dist > border * 0.8) & outer
    paper[edge] = (205, 205, 200)
    rgb = np.where(mb[..., None] > 0, src.astype(np.float32), paper)
    return rgb.astype(np.uint8), cv2.GaussianBlur(a, (0, 0), 0.6)


def _blend_rgba(dst, rgb, a, alpha=1.0):
    a3 = (a * alpha)[..., None]
    return (dst.astype(np.float32) * (1 - a3) + rgb.astype(np.float32) * a3).astype(np.uint8)


def _tail(ctx, n):
    """上一镜最后 n 帧的下标。"""
    n = min(n, len(ctx.frames))
    return list(range(len(ctx.frames) - n, len(ctx.frames)))


# ======================================================================
# 不需要抠轮廓的转场
# ======================================================================

def dissolve(prev, nxt, p):
    """B1 叠化：两个镜头真正重叠的交叉叠化（用余量帧），ghost>0 时带新画面的半透明偏移残影（一年秋 T13）。"""
    n = max(2, int(p.get('frames', 8)))
    h1, h2 = n // 2, n - n // 2
    a = prev.frames[-h1:] + prev.post[:h2]
    b = nxt.pre[-h1:] + nxt.frames[:h2]
    if len(a) < n or len(b) < n:
        a = prev.frames[-h1:] + [prev.frames[-1]] * h2
        b = [nxt.frames[0]] * h1 + nxt.frames[:h2]
    ghost = p.get('ghost', 0)
    for k in range(n):
        t = (k + 0.5) / n
        f = _mix(a[k], b[k], t)
        if ghost and t > 0.5:
            sh = np.roll(b[k], int(ghost * nxt.w), axis=1)
            f = _mix(f, sh, 0.3 * (1 - t) * 2)
        if k < h1: prev.frames[len(prev.frames) - h1 + k] = f
        else: nxt.frames[k - h1] = f


def dip_black(prev, nxt, p):
    """B2 黑场：上一镜压黑、下一镜从黑里亮起来。"""
    n = max(2, int(p.get('frames', 10)))
    h1 = n // 2
    for j, i in enumerate(_tail(prev, h1)):
        prev.frames[i] = (prev.frames[i].astype(np.float32) * (1 - (j + 1) / h1)).astype(np.uint8)
    for k in range(min(n - h1, len(nxt.frames))):
        nxt.frames[k] = (nxt.frames[k].astype(np.float32) * ((k + 1) / (n - h1))).astype(np.uint8)


def flash_white(prev, nxt, p):
    """切点闪白：上一镜最后几帧升白，下一镜开头几帧从白里退出来。"""
    n = max(2, int(p.get('frames', 4)))
    up, down = n // 2, n - n // 2
    white = np.full_like(nxt.frames[0], 255)
    for j, i in enumerate(_tail(prev, up)):
        prev.frames[i] = _mix(prev.frames[i], white, (j + 1) / (up + 1))
    for k in range(min(down, len(nxt.frames))):
        nxt.frames[k] = _mix(white, nxt.frames[k], (k + 1) / (down + 1))


def _glitch_frame(f, I, rng, S, bottom_band=False):
    h, w = f.shape[:2]
    out = f.copy()
    # 横条错位：3-6 条，每条高 3-8% 画面，左右错开 3-6% 画面宽
    for _ in range(int(2 + 4 * I)):
        bh = int(h * rng.uniform(0.03, 0.08)); y0 = int(rng.uniform(0, h - bh))
        out[y0:y0 + bh] = np.roll(out[y0:y0 + bh], int(rng.choice([-1, 1]) * w * rng.uniform(0.03, 0.06) * I), axis=1)
    # RGB 分离：红左、青右，最大 20px
    dx = int(20 * S * I)
    if dx:
        out[..., 0] = np.roll(out[..., 0], -dx, axis=1)
        out[..., 2] = np.roll(out[..., 2], dx, axis=1)
    # 强的几帧：局部色相反转成品红/绿
    if I > 0.8:
        bh = int(h * 0.12); y0 = int(rng.uniform(0.2, 0.7) * h)
        seg = out[y0:y0 + bh].copy(); out[y0:y0 + bh] = seg[..., [1, 0, 2]]
    if bottom_band:
        # 底部 10% 品红/绿色带（一年秋 f85-f86）：这一条画面自己错开绿通道再偏色，乘在原像素上，暗处仍是暗的；
        # 叠一块固定颜色的话，暗场景里会变成一条和画面无关的实心色条
        y0 = int(h * 0.9)
        seg = out[y0:].astype(np.float32)
        seg[..., 1] = np.roll(seg[..., 1], int(rng.choice([-1, 1]) * w * 0.02), axis=1)
        tint = np.float32([1.45, 0.5, 1.4]) if rng.random() < 0.5 else np.float32([0.55, 1.4, 0.65])
        out[y0:] = (seg * tint).clip(0, 255).astype(np.uint8)
    return out


def glitch(prev, nxt, p):
    """B3 数字故障：以切点为中心 9 帧（前 4 帧在上一镜、后 5 帧在下一镜），横条错位 + RGB 分离 + 局部色相反转，
    强度先升后降（一年秋 f81-f89）。"""
    I = p.get('curve', [0.3, 0.5, 0.9, 1.0, 1.0, 1.0, 0.5, 0.3, 0.1])
    rng = np.random.default_rng(p.get('seed', 3))
    S = _S(prev)
    pre = _tail(prev, 4)
    for j, i in enumerate(pre):
        prev.frames[i] = _glitch_frame(prev.frames[i], I[j], rng, S)
    for k in range(min(len(I) - 4, len(nxt.frames))):
        nxt.frames[k] = _glitch_frame(nxt.frames[k], I[4 + k], rng, S, bottom_band=k < 2)


def _butterfly(size, color, flap):
    """简化蝴蝶：上下两对翅膀（椭圆）+ 细身体；flap 0-1 是翅膀张开程度（扇翅时左右收窄）。"""
    from PIL import Image as _I, ImageDraw as _D
    S2 = size * 2
    im = _I.new('RGBA', (S2, S2), (0, 0, 0, 0)); d = _D.Draw(im)
    c = S2 / 2; sx = 0.35 + 0.65 * flap
    for side in (-1, 1):
        d.ellipse([c + side * size * 0.05 * sx, c - size * 0.55, c + side * size * 0.95 * sx, c + size * 0.05] if side > 0 else
                  [c - size * 0.95 * sx, c - size * 0.55, c - size * 0.05 * sx, c + size * 0.05], fill=color)
        d.ellipse([c + side * size * 0.05 * sx, c, c + side * size * 0.65 * sx, c + size * 0.5] if side > 0 else
                  [c - size * 0.65 * sx, c, c - size * 0.05 * sx, c + size * 0.5], fill=color)
    d.line([(c, c - size * 0.4), (c, c + size * 0.45)], fill=(30, 20, 40, 255), width=max(1, size // 12))
    return np.asarray(im).astype(np.float32) / 255


def _laser_butterflies(frame, k, n0, origin, S, seed=7):
    """镭射蝴蝶（此刻 22.07 秒）：6 帧内从 1 只变 12 只，从 origin 向四面八方扩散、飞满全屏；粉、绿、白三色，每只 RGB 错位 3-6px，带 3 帧拖影。
    k 是蝴蝶出现后的第几帧，n0 是蝴蝶段总帧数。12 只的方向按 360° 均分（各带 ±12° 随机，先出生的几只方向错开），
    每只的速度按「到它那个方向的画框边有多远、出生后还剩几帧」反推，最后一帧正好飞到画框边外。"""
    rng = np.random.default_rng(seed)
    h, w = frame.shape[:2]
    out = frame.astype(np.float32)
    cols = [(255, 120, 220, 255), (120, 255, 170, 255), (250, 250, 255, 255)]
    off = rng.uniform(0, 360)
    slots = rng.permutation(12)
    bs = []
    for i in range(12):
        born = 0 if i == 0 else int(1 + 5 * i / 11)
        ang = off + 30 * slots[i] + rng.uniform(-12, 12)
        sz = int(rng.uniform(70, 150) * S)
        r = math.radians(ang); cx, cy = math.cos(r), math.sin(r)
        # 沿这个方向到画框边的距离，再多飞半只蝴蝶，正好整只出画
        edge = min((w - origin[0]) / cx if cx > 1e-6 else (-origin[0] / cx if cx < -1e-6 else 1e9),
                   (h - origin[1]) / cy if cy > 1e-6 else (-origin[1] / cy if cy < -1e-6 else 1e9)) + sz * 0.5
        u_end = max(1, n0 - 1 - born)
        sp = edge / (w * u_end * (1 + 0.15 * u_end)) * rng.uniform(1.0, 1.2)
        bs.append(dict(born=born, ang=ang, sp=sp, sz=sz, col=cols[i % 3], ph=rng.uniform(0, 6.28)))
    for lag, al in ((2, 0.25), (1, 0.45), (0, 1.0)):                      # 拖影：前两帧的位置淡淡留着
        kk = k - lag
        for b in bs:
            u = kk - b['born']
            if u < 0: continue
            r = math.radians(b['ang']); dist = b['sp'] * w * u * (1 + 0.15 * u)
            x, y = origin[0] + dist * math.cos(r), origin[1] + dist * math.sin(r)
            spr = _butterfly(b['sz'], b['col'], 0.5 + 0.5 * math.sin(b['ph'] + 2.2 * kk))
            sh = int(rng.uniform(3, 6) * S)
            for ch, dx in ((0, -sh), (1, 0), (2, sh)):                     # RGB 错位：红往左、蓝往右
                x0, y0 = int(x - spr.shape[1] / 2 + dx), int(y - spr.shape[0] / 2)
                xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + spr.shape[1]), min(h, y0 + spr.shape[0])
                if xa >= xb or ya >= yb: continue
                sp = spr[ya - y0:yb - y0, xa - x0:xb - x0]
                a_ = sp[..., 3] * al
                out[ya:yb, xa:xb, ch] = out[ya:yb, xa:xb, ch] * (1 - a_) + sp[..., ch] * 255 * a_
    return out.clip(0, 255).astype(np.uint8)


def mosaic(prev, nxt, p):
    """B4 结尾三连（此刻 22.07-22.67 秒）：上一镜最后 9 帧镭射蝴蝶从画面里飞出、越飞越多；切点前 3 帧紫色拖影（多帧叠加 + 方向模糊 + 推紫，
    不是平涂紫）；切点后 8 帧马赛克数据损坏：一列列竖向堆叠的方块，块里是上一镜 / 下一镜错位取来的图像、绿通道偏移、粉绿调色，
    首帧盖住画面一半，逐帧减到没有。butterflies=false 关掉蝴蝶。"""
    rng = np.random.default_rng(p.get('seed', 4))
    S = _S(prev); h, w = nxt.h, nxt.w
    smear = int(p.get('smear', 3))
    idx = _tail(prev, smear + 2)
    for j, i in enumerate(idx[2:]):
        stack = np.mean([prev.frames[i].astype(np.float32), prev.frames[i - 1], prev.frames[i - 2]], axis=0)
        f = _motion_blur(stack.astype(np.uint8), int((15 + 8 * j) * S), p.get('smear_angle', 20.0)).astype(np.float32)
        lum = f.mean(axis=2, keepdims=True)
        f = 0.35 * f + 0.65 * lum * np.float32([1.05, 0.55, 1.25])         # 推紫：保留明暗和条纹，色相往紫偏
        prev.frames[i] = f.clip(0, 255).astype(np.uint8)
    if p.get('butterflies', True):
        # 蝴蝶在紫色拖影之后画：原片 f669-f671 画面糊成紫色时蝴蝶在最前面，一路飞到画框边
        nb = min(len(prev.frames), 9)
        # 起飞点：画面中心，往主体（原片是纸袋上的蝴蝶印花）偏 30%；主体在画角时蝴蝶也不会挤在角落里
        sub = _good_subject(prev, len(prev.frames) - nb)
        c = _centroid(sub[1]) if sub is not None else (0.5 * w, 0.5 * h)
        org = (0.5 * w + 0.3 * (c[0] - 0.5 * w), 0.5 * h + 0.3 * (c[1] - 0.5 * h))
        for j, i in enumerate(_tail(prev, nb)):
            prev.frames[i] = _laser_butterflies(prev.frames[i], j, nb, org, S)
    last = prev.frames[-1]
    n = int(p.get('frames', 8))
    tints = [np.float32([0.6, 1.25, 0.75]), np.float32([1.2, 0.7, 1.1]), np.float32([1.15, 1.15, 1.15])]
    for k in range(min(n, len(nxt.frames))):
        f = nxt.frames[k].copy()
        cover = 0.5 * (1 - k / n) ** 1.3
        cols = rng.choice(np.arange(0, w, int(40 * S)), size=max(1, int(6 * (1 - k / n)) + 1), replace=False)
        area = 0
        while area < cover * w * h:
            bw = int(rng.uniform(16, 200) * S); bh = int(rng.uniform(16, 120) * S)
            x = int(np.clip(rng.choice(cols) + rng.normal(0, 30 * S), 0, w - bw)); y = int(rng.uniform(0, h - bh))
            src = last if rng.random() < 0.6 else nxt.frames[min(len(nxt.frames) - 1, k + 3)]
            sx, sy = int(rng.uniform(0, w - bw)), int(rng.uniform(0, h - bh))
            blk = src[sy:sy + bh, sx:sx + bw].astype(np.float32)
            g = np.roll(blk[..., 1], int(rng.uniform(-8, 8) * S), axis=1); blk[..., 1] = g      # 绿通道错位
            blk = blk * tints[rng.integers(3)]
            f[y:y + bh, x:x + bw] = blk.clip(0, 255).astype(np.uint8)
            area += bw * bh
            if bw * bh == 0: break
        nxt.frames[k] = f


def light_leak(prev, nxt, p):
    """B5 漏光（旷野 19.18 秒，11 帧）：上一镜 2 帧压红变暗 → 新镜头 1 帧粉紫过曝 → 2 帧橙红光加两条竖向黄白光带 → 6 帧暖棕退去。"""
    for i in _tail(prev, 2):
        prev.frames[i] = (prev.frames[i].astype(np.float32) * (0.95, 0.55, 0.5)).clip(0, 255).astype(np.uint8)
    h, w = nxt.h, nxt.w
    xx = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
    bands = np.exp(-((xx - 0.18) / 0.05) ** 2) + np.exp(-((xx - 0.5) / 0.06) ** 2)
    seq = ['pink', 'orange', 'orange'] + ['warm'] * 6
    for k, kind in enumerate(seq):
        if k >= len(nxt.frames): break
        f = nxt.frames[k].astype(np.float32)
        if kind == 'pink':
            f = f * 0.3 + np.array((255, 175, 230), np.float32) * 0.7
        elif kind == 'orange':
            f = 255 - (255 - f) * (255 - np.array((255, 110, 40), np.float32)) / 255 * 0.55 - (255 - f) * 0.1   # 滤色
            f = f + bands * np.array((255, 240, 180), np.float32) * 0.8
        else:
            s = 0.6 * (1 - (k - 3) / 6)
            f = f * (1 - s) + f * np.array((1.12, 0.95, 0.72), np.float32) * s
        nxt.frames[k] = f.clip(0, 255).astype(np.uint8)


def flash_pip(prev, nxt, p):
    """B6 闪白 + 上一镜缩成左下角圆角画中画（旷野 10.18 秒）：上一镜叠白 15%→95%，切点后白退掉，
    上一镜从全屏 3 帧缩到宽 29.6%（左下锚定，圆角），里面继续实时播放，停 hold 帧后消失。"""
    S = _S(prev); h, w = nxt.h, nxt.w
    white = np.full_like(prev.frames[0], 245)
    for j, i in enumerate(_tail(prev, 4)):
        prev.frames[i] = _mix(prev.frames[i], white, [0.15, 0.4, 0.75, 0.95][j])
    scales = [1.0, 0.62, 0.35, 0.296]; whites = [0.95, 0.6, 0.3, 0.0]
    hold = int(p.get('hold', 12))
    live = prev.post
    mx, my, rad = int(43 * S), int(40 * S), int(15 * S)
    for k in range(min(len(scales) + hold, len(nxt.frames))):
        sc = scales[min(k, 3)]
        src = live[min(k, len(live) - 1)] if live else prev.frames[-1]
        pw, ph = max(2, int(w * sc)), max(2, int(h * sc))
        pip = cv2.resize(src, (pw, ph), interpolation=cv2.INTER_AREA)
        x0 = int(mx * min(1, (1 - sc) / (1 - 0.296))); y1 = h - int(my * min(1, (1 - sc) / (1 - 0.296)))
        y0 = y1 - ph
        f = nxt.frames[k].copy()
        m = np.zeros((ph, pw), np.uint8)
        cv2.rectangle(m, (rad, 0), (pw - rad, ph), 255, -1); cv2.rectangle(m, (0, rad), (pw, ph - rad), 255, -1)
        for cx, cy in ((rad, rad), (pw - rad, rad), (rad, ph - rad), (pw - rad, ph - rad)):
            cv2.circle(m, (cx, cy), rad, 255, -1)
        a = (m.astype(np.float32) / 255)[..., None]
        reg = f[max(0, y0):y1, x0:x0 + pw]
        a2 = a[ph - reg.shape[0]:, :reg.shape[1]]; p2 = pip[ph - reg.shape[0]:, :reg.shape[1]]
        f[max(0, y0):y1, x0:x0 + pw] = (reg * (1 - a2) + p2 * a2).astype(np.uint8)
        if k < 4 and whites[k] > 0: f = _mix(f, white, whites[k])
        nxt.frames[k] = f


def grid_flip(prev, nxt, p):
    """B7 九宫格（moment 10.47-12.47 秒）：上一镜最后 18 帧淡入三等分深色细线；切点后下一镜按九宫格逐格「翻牌」，
    每格硬切、随机顺序、间隔 2-6 帧，没翻到的格子停在上一镜最后一帧；网格线保留到这个镜头位结束。"""
    rng = np.random.default_rng(p.get('seed', 7))
    S = _S(prev); h, w = nxt.h, nxt.w
    lw = max(1, int(2 * S))

    def lines(f, a):
        g = f.copy()
        for x in (w // 3, 2 * w // 3): g[:, x - lw // 2:x - lw // 2 + lw] = (30, 30, 30)
        for y in (h // 3, 2 * h // 3): g[y - lw // 2:y - lw // 2 + lw] = (30, 30, 30)
        return _mix(f, g, a)
    fade = _tail(prev, int(p.get('fade', 18)))
    for j, i in enumerate(fade):
        prev.frames[i] = lines(prev.frames[i], (j + 1) / len(fade))
    order = rng.permutation(9); times, t = [], 0
    for _ in order:
        times.append(t); t += int(rng.integers(2, 7))
    last = prev.frames[-1]
    for k in range(len(nxt.frames)):
        f = nxt.frames[k].copy()
        for cell, t0 in zip(order, times):
            if k < t0:
                r, c = divmod(int(cell), 3)
                ys, ye = r * h // 3, (r + 1) * h // 3; xs, xe = c * w // 3, (c + 1) * w // 3
                f[ys:ye, xs:xe] = last[ys:ye, xs:xe]
        nxt.frames[k] = lines(f, 1.0)


def vinyl(prev, nxt, p):
    """B8 黑胶唱片圈入（富士山下 8.07 秒）：切点时一张盖满全屏的黑胶出现，中心孔里是上一镜、孔外已是下一镜；
    外径 4 帧强 ease-out 从 2.2 倍画宽缩到 0.43 倍，孔里的上一镜跟着等比缩小；拼贴风封套从左侧滑入 3 帧、停 2 帧、加速滑出 6 帧把唱片收走。
    唱片和封套用 props.py 画（沟槽、曲目分隔纹、扇形反光；旧纸、墨溅、胶片、剪刀），都带投影。"""
    import props
    from PIL import Image
    h, w = nxt.h, nxt.w
    last = prev.frames[-1]
    Ds = [2.2, 1.10, 0.70, 0.47, 0.43]
    cx, cy = w / 2, h * 0.51
    sw = int(0.47 * w)
    thumbs = [prev.frames[len(prev.frames) // 2], last, nxt.frames[min(6, len(nxt.frames) - 1)]]
    sleeve, pad = props.drop_shadow(props.record_sleeve(sw, thumbs, seed=p.get('seed', 11)), blur=max(4, w // 90), offset=(w // 160, w // 120))
    sleeve = np.array(sleeve).astype(np.float32)
    right_in = [0.30, 0.437, 0.472, 0.472, 0.472]
    right_out = [0.454, 0.427, 0.385, 0.327, 0.243, 0.127, -0.1]
    total = len(Ds) + 2 + len(right_out)
    cache = {}
    for k in range(min(total, len(nxt.frames))):
        f = nxt.frames[k].astype(np.float32)
        D = Ds[min(k, len(Ds) - 1)] * w
        sr, rec_dx = None, 0
        if k >= 2:
            j = k - 2
            sr = right_in[j] if j < len(right_in) else right_out[min(j - len(right_in), len(right_out) - 1)]
            if j >= len(right_in): rec_dx = (sr - 0.472) * w
        if not (k >= 2 + len(right_in) + 4):
            Di = int(D)
            if Di not in cache: cache[Di] = props.vinyl_disc(Di)
            rgb, al, hole_r = cache[Di]
            ox, oy = cx + rec_dx - Di / 2, cy - Di / 2
            # 孔里：上一镜以唱片圆心为中心、按唱片缩小的比例同步缩小
            sc = D / (2.2 * w)          # 第一帧孔径约 0.97 倍画宽，上一镜原大；之后跟唱片同比例缩小
            A = np.array([[sc, 0, cx + rec_dx - sc * w / 2], [0, sc, cy - sc * h / 2]], np.float32)
            inner = cv2.warpAffine(last, A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101).astype(np.float32)
            yy, xx = np.ogrid[0:h, 0:w]
            hole = np.clip(hole_r + 0.5 - np.hypot(xx - (cx + rec_dx), (yy - cy) / 0.985), 0, 1)[..., None]
            f = f * (1 - hole) + inner * hole
            # 唱片本体（带一点投影）
            x0, y0 = int(round(ox)), int(round(oy))
            xs, ys, xe, ye = max(0, x0), max(0, y0), min(w, x0 + Di), min(h, y0 + Di)
            if xe > xs and ye > ys:
                sub = rgb[ys - y0:ye - y0, xs - x0:xe - x0].astype(np.float32); a2 = al[ys - y0:ye - y0, xs - x0:xe - x0][..., None]
                shoff = max(2, w // 150)
                sh = np.zeros((h, w), np.float32); sh[ys:ye, xs:xe] = al[ys - y0:ye - y0, xs - x0:xe - x0]
                sh = cv2.GaussianBlur(np.roll(np.roll(sh, shoff, 0), shoff, 1), (0, 0), max(2, w / 120))[..., None] * 0.45
                f = f * (1 - sh)
                f[ys:ye, xs:xe] = f[ys:ye, xs:xe] * (1 - a2) + sub * a2
        if sr is not None:
            xr = int(sr * w); x0 = xr - sw - pad; y0 = int(cy - sw / 2) - pad
            H2, W2 = sleeve.shape[:2]
            xs, ys, xe, ye = max(0, x0), max(0, y0), min(w, x0 + W2), min(h, y0 + H2)
            if xe > xs and ye > ys:
                sub = sleeve[ys - y0:ye - y0, xs - x0:xe - x0]; a2 = sub[..., 3:4] / 255
                f[ys:ye, xs:xe] = f[ys:ye, xs:xe] * (1 - a2) + sub[..., :3] * a2
        nxt.frames[k] = f.clip(0, 255).astype(np.uint8)


def window_reveal(prev, nxt, p):
    """B9 窗口撑开（富士山下 2.0 秒，原片 f60-f64）：切点前 5 帧，上一镜画面中间的横向窗口里先换成下一镜，
    窗口逐帧上下撑开，窗外填黑（和海报的黑边接上）；切点后下一镜满屏。上下沿取原片实测（像素 /1440）。
    窗里的下一镜用它入点之前的余量帧，没有余量就停在下一镜首帧。"""
    h = nxt.h
    y0s = p.get('y0s', [463, 369, 277, 185, 92]); y1s = p.get('y1s', [1063, 1105, 1189, 1273, 1356])
    n = min(len(y0s), len(prev.frames))
    pre = list(nxt.pre or [])
    for j, i in enumerate(_tail(prev, n)):
        src = pre[len(pre) - n + j] if len(pre) >= n else nxt.frames[0]
        jj = len(y0s) - n + j
        a, b = int(y0s[jj] / 1440 * h), int(y1s[jj] / 1440 * h)
        f = np.zeros_like(prev.frames[i]); f[a:b] = src[a:b]
        prev.frames[i] = f


def _zoom(f, z, cx=None, cy=None):
    h, w = f.shape[:2]
    A = _aff(w / 2 if cx is None else cx, h / 2 if cy is None else cy, z)
    return cv2.warpAffine(f, A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)


def push_impact(prev, nxt, p):
    """B10 推镜冲击（富士山下 14.7 秒）：上一镜最后 3 帧数码推近 1.02→1.16，新镜头开头 4 帧继续推 1.08→1.24，再 4 帧回到原大。"""
    for z, i in zip([1.02, 1.09, 1.16], _tail(prev, 3)):
        prev.frames[i] = _zoom(prev.frames[i], z)
    zs = [1.08, 1.13, 1.19, 1.24, 1.17, 1.10, 1.04, 1.0]
    for k, z in enumerate(zs[:len(nxt.frames)]):
        nxt.frames[k] = _zoom(nxt.frames[k], z)


def _motion_blur(f, length, angle=0.0):
    L = max(1, int(length))
    if L < 2: return f
    k = np.zeros((L, L), np.float32); k[L // 2, :] = 1.0 / L
    if angle: k = cv2.warpAffine(k, cv2.getRotationMatrix2D((L / 2, L / 2), angle, 1.0), (L, L)); k /= max(k.sum(), 1e-6)
    return cv2.filter2D(f, -1, k)


def whip(prev, nxt, p):
    """B11 甩镜切：上一镜最后 4 帧加速往一侧甩（位移 + 横向运动模糊），新镜头开头 4 帧从另一侧甩进来减速看清。"""
    S = _S(prev); d = -1 if p.get('direction', 'left') == 'left' else 1
    w = prev.w
    for j, i in enumerate(_tail(prev, 4)):
        sh, bl = [0.05, 0.12, 0.22, 0.35][j], [20, 45, 80, 120][j]
        prev.frames[i] = _whip_shift(prev.frames[i], d * sh * w, bl * S)
    for k in range(min(4, len(nxt.frames))):
        sh, bl = [0.30, 0.18, 0.08, 0.02][k], [110, 70, 35, 12][k]
        nxt.frames[k] = _whip_shift(nxt.frames[k], -d * sh * w, bl * S)


def _whip_shift(f, dx, blur):
    """横移 dx 像素 + 横向运动模糊。空出来的一侧用镜像补、再重糊，不用整幅环绕平移（会露出对面画面的竖条）。"""
    h, w = f.shape[:2]
    g = cv2.warpAffine(f, np.float32([[1, 0, dx], [0, 1, 0]]), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    g = _motion_blur(g, blur)
    gap = int(abs(dx))
    if gap < 2: return g
    fill = cv2.GaussianBlur(_motion_blur(g, blur * 3 + gap * 0.5), (0, 0), sigmaX=2, sigmaY=max(3.0, h * 0.008))
    a = np.zeros(w, np.float32)
    if dx > 0: a[:gap] = 1
    else: a[w - gap:] = 1
    a = cv2.GaussianBlur(a[None, :], (0, 0), sigmaX=max(2.0, blur * 0.3))[0][None, :, None]
    return (g * (1 - a) + fill * a).astype(np.uint8)


def wipe(prev, nxt, p):
    """B22 藏剪，三种（mode 不写时按 note 判）：
    pillar 前景擦除：一根虚化深色竖柱从左往右扫过画面，柱子左边是新镜头、右边是旧镜头（旷野 5.55 秒、苏州、甜啦啦木柱）；
    blur 运动模糊藏剪：切点前后各 n/2 帧沿翻动方向加运动模糊，剪点藏在糊里（一年秋翻页）；
    match 动作/形状匹配切：两镜动作或形状接上，直接硬切，不加任何画面（一年秋纸袋对纸袋、甜啦啦甩甜筒接住、旷野推杯）。"""
    note = p.get('note') or ''
    mode = p.get('mode') or ('blur' if ('翻页' in note or '运动模糊' in note) else
                             'match' if any(k in note for k in ('匹配', '顺接', '对纸袋', '接住')) else 'pillar')
    if mode == 'match': return True
    if mode == 'blur':
        n = max(2, int(p.get('frames', 4))); h = n // 2 + n % 2
        for j, i in enumerate(_tail(prev, h)):
            prev.frames[i] = _motion_blur(prev.frames[i], int(nxt.w * 0.06 * (j + 1) / h), p.get('angle', 90.0))
        for k in range(min(n // 2, len(nxt.frames))):
            nxt.frames[k] = _motion_blur(nxt.frames[k], int(nxt.w * 0.06 * (n // 2 - k) / max(1, n // 2)), p.get('angle', 90.0))
        return True
    n = int(p.get('frames', 8)); h, w = nxt.h, nxt.w
    bar = int(w * 0.28)
    xx = np.arange(w, dtype=np.float32)[None, :]
    for k in range(n):
        x = -bar + (w + 2 * bar) * ease_in_out((k + 1) / n)
        f_prev = prev.frames[-1] if k >= n // 2 else prev.frames[len(prev.frames) - n // 2 + k]
        f_next = nxt.frames[min(k, len(nxt.frames) - 1)]
        left = (xx < x - bar / 2).astype(np.float32)[..., None]
        f = f_next * left + f_prev * (1 - left)
        d = np.exp(-((xx - x) / (bar * 0.35)) ** 2)[..., None]
        f = f * (1 - d * 0.92) + np.array((18, 18, 20), np.float32) * d * 0.92
        f = f.astype(np.uint8)
        if k < n // 2: prev.frames[len(prev.frames) - n // 2 + k] = f
        else: nxt.frames[k - n // 2] = f


# ======================================================================
# 需要抠主体的转场
# ======================================================================

def _b12_base(prev, k):
    """切点后第 k 帧的「旧背景」：上一次 B12 留下的合成画面 > 上一镜的 post 余量帧 > 上一镜倒放往返（没有余量帧时的兜底）。
    返回 (画面, 这帧已经贴进来的前景蒙版或 None)。"""
    carry = getattr(prev, 'b12_carry', None)
    if carry and k < len(carry): return carry[k]
    if k < len(prev.post): return prev.post[k], None
    n = len(prev.frames)
    if n < 2: return prev.frames[-1], None
    m = (k + 1) % (2 * (n - 1))
    return prev.frames[n - 1 - m if m <= n - 1 else m - (n - 1)], None


def _subject_after(prev, nxt, p):
    """B12 after=true（苏州河 f32、f53 实测）：切点之后才入场。底图继续放上一镜的后续画面，下一镜主体（逐帧抠像，人还在动）
    按 alphas 逐帧显形（f32-f34：0.3/0.6/1.0），frames 帧内从下方 rise 处 ease-out 上滑、scale0→1 放大落回原位；
    bg_dissolve=[a, b]：第 a-b 帧把底图线性叠化成这一镜自己的画面（f66-f75 = 第 13-22 帧）；不写就一直保留旧背景，
    并把超出这一镜的合成画面（carry 帧，默认 30）留给下一次 B12 当底图。"""
    orig = list(nxt.frames)
    n0 = len(orig)
    if n0 < 2: return False

    def sub_at(k):
        if k < n0: return _subject(nxt, k)
        m = (k - n0 + 1) % (2 * (n0 - 1))               # 超出镜头位：主体倒放往返
        kk = n0 - 1 - m if m <= n0 - 1 else m - (n0 - 1)
        s = _subject(nxt, kk)
        return (orig[kk], s[1]) if s is not None else None

    first = sub_at(0)
    if first is None: return False
    c = _centroid(first[1])
    n = max(2, int(p.get('frames', 18)))
    rise, s0 = p.get('rise', 0.39) * nxt.h, p.get('scale0', 1.0)
    alphas = p.get('alphas', [0.3, 0.6, 1.0])
    dis = p.get('bg_dissolve')
    total = min(n0, dis[1] + 1) if dis else n0 + int(p.get('carry', 30))
    carry = []
    for k in range(total):
        bg, bm = _b12_base(prev, k)
        if dis and k >= dis[0]:
            u = min(1.0, (k - dis[0] + 1) / max(1, dis[1] - dis[0] + 1))
            bg = _mix(bg, orig[k], u)
            if bm is not None: bm = bm * (1 - u)
        sub = sub_at(k)
        t = ease_out(min(1.0, (k + 1) / n))
        A = _aff(c[0], c[1], s0 + (1 - s0) * t, dy=rise * (1 - t)) if t < 1 else None
        a = alphas[k] if k < len(alphas) else 1.0
        if k < n0:
            if bm is not None: nxt.fg_extra[k] = np.maximum(nxt.fg_extra.get(k, 0), bm)
            nxt.frames[k] = _paste(bg, sub[0], sub[1], A, a, nxt, k) if sub is not None else bg
            nxt.bg_replaced = getattr(nxt, 'bg_replaced', set()) | {k}
        elif sub is None:
            carry.append((bg, bm))
        else:
            sm = (sub[1] if A is None else cv2.warpAffine(sub[1], A, (nxt.w, nxt.h))) * a
            carry.append((_paste(bg, sub[0], sub[1], A, a), sm if bm is None else np.maximum(bm, sm)))
    if carry: nxt.b12_carry = carry
    return True


def subject_first(prev, nxt, p):
    """B12 下一镜主体先入场。mode=rise（苏州河）：主体在上一镜最后 16-22 帧里从下往上滑入、由小变大，前 3 帧淡入，
    到切点落在它在下一镜里的位置；mode=fade（moment 18.8 秒、富士山下 8.2 秒）：主体原位半透明浮现 15%→60%→不透明，再硬换背景；
    mode=drop（接力 1.8 秒）从上方掉进来；mode=walk_on（接力 3.9 秒）缩小的真实抠像在上一镜里走。
    after=true：改在切点之后入场、保留旧背景（见 _subject_after）。"""
    if p.get('after'): return _subject_after(prev, nxt, p)
    n = min(int(p.get('frames', 16)), len(prev.frames) - 1)
    sub = _subject(nxt, 0)
    if sub is None or n < 2: return False
    src, m0 = sub
    c = _centroid(m0)
    if p.get('mode', 'rise') == 'fade':
        # 第 j 帧贴「下一镜入点前第 n−j 帧」的活动主体：入点前没有解码余量，用入点后第 n−j 帧（以切点为镜像）代替，蒙版和画面同一帧；
        # alphas 按帧给不透明度（一年秋 f46-f55 实测），没写时 15%→60% 线性再不透明
        ramp = int(n * 0.6)
        alphas = p.get('alphas')
        for j, i in enumerate(_tail(prev, n)):
            a = alphas[min(j, len(alphas) - 1)] if alphas else (0.15 + 0.45 * j / max(1, ramp) if j < ramp else 1.0)
            live = _subject(nxt, min(n - j, len(nxt.frames) - 1))
            s_, m_ = live if live is not None else (src, m0)
            prev.frames[i] = _paste(prev.frames[i], s_, m_, None, a, prev, i)
        return True
    if p.get('mode') == 'drop':
        # 接力 1.8 秒：下一镜主角从画面上方掉进来（加速下落 + 纵向运动模糊），落到它在下一镜里的位置，落地一帧压扁再回弹
        bb = _bbox(m0)
        if bb is None: return False
        fall = bb[3] + 0.05 * prev.h
        for j, i in enumerate(_tail(prev, n)):
            t = (j + 1) / n
            if t < 0.85:
                u = t / 0.85; dy = -fall * (1 - u * u); L = int(max(1, 0.12 * fall * u))
                s_ = cv2.blur(src, (1, L)) if L > 2 else src; m_ = cv2.blur(m0, (1, L)) if L > 2 else m0
                prev.frames[i] = _paste(prev.frames[i], s_, m_, _aff(c[0], bb[3], dy=dy), 1.0, prev, i)
            else:
                sq = 0.88 if t < 0.93 else 1.0
                prev.frames[i] = _paste(prev.frames[i], src, m0, _aff(c[0], bb[3], sx=2 - sq, sy=sq), 1.0, prev, i)
        return True
    if p.get('mode') == 'walk_on':
        # 接力 3.9 秒：下一镜主角（真实抠像，还在走）缩成 0.3 倍，从镜头位 30% 处起出现在上一镜画面中部，像在墙上散步
        n = max(2, int(len(prev.frames) * 0.7)); sc = p.get('scale', 0.3)
        bb = _bbox(m0)
        if bb is None: return False
        for j, i in enumerate(_tail(prev, n)):
            live = _subject(nxt, min(j, len(nxt.frames) - 1))
            s_, m_ = live if live is not None else (src, m0)
            A = _aff(c[0], bb[3], sc, dx=0.5 * prev.w - c[0], dy=0.62 * prev.h - bb[3])
            prev.frames[i] = _paste(prev.frames[i], s_, m_, A, min(1.0, (j + 1) / 3), prev, i)
        return True
    rise = p.get('rise', 0.45) * prev.h
    s0 = p.get('scale0', 0.7)
    for j, i in enumerate(_tail(prev, n)):
        t = ease_out((j + 1) / n)
        A = _aff(c[0], c[1], s0 + (1 - s0) * t, dy=rise * (1 - t))
        prev.frames[i] = _paste(prev.frames[i], src, m0, A, min(1.0, (j + 1) / 3), prev, i)
    return True


def silhouette_preview(prev, nxt, p):
    """C4 灰色人形预告（moment 0.8-1.0 秒，原片 f24-f30 共 7 帧）：下一镜人物的轮廓从画面深处走向镜头，
    逐帧在「平涂冷灰剪影」和「下一镜真人抠像半透明叠上」两种状态间交替。
    帧表（原片实测，合成后灰色 150-176、真人帧不透明度 0.45-0.6）：脚底中心 x 22.5%→43.5%、y 69%→85%，高度 13%→47% 画面高。
    人形记进 prev.sil_layer（帧 → (框, rgb, alpha)），A7 开场把它盖在界面卡之上、螃蟹之下。"""
    sub = _subject(nxt, 0)
    if sub is None: return False
    src, m0 = sub
    bb = _bbox(m0)
    hgt = max(1.0, float(bb[3] - bb[1] + 1)); fx_, fy_ = (bb[0] + bb[2]) / 2, float(bb[3])
    # (脚底 x, 脚底 y, 高度, 状态, 不透明度)，原片 f24-f30
    keys = [(.225, .69, .13, 'gray', .5), (.265, .73, .21, 'gray', .8), (.315, .76, .26, 'real', .5), (.375, .80, .35, 'real', .45),
            (.41, .84, .44, 'gray', .85), (.425, .845, .46, 'real', .6), (.435, .85, .47, 'real', .55)]
    keys = keys[-int(p.get('frames', 7)):]
    gray = np.empty_like(src); gray[:] = (172, 177, 186)
    g = cv2.cvtColor(cv2.cvtColor(src, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    real = (_mix(src, g, 0.3).astype(np.float32) * 0.78 + 45).astype(np.uint8)   # 真人帧降饱和 30%、暗部略提（原片合成后衣服暗部 68-80）
    prev.sil_layer = {}
    S = _S(prev)
    for (x, y, th, mode, a), i in zip(keys, _tail(prev, len(keys))):
        s = th * prev.h / hgt
        A = _aff(fx_, fy_, s, dx=x * prev.w - fx_, dy=y * prev.h - fy_)
        mw = cv2.warpAffine(m0, A, (prev.w, prev.h), flags=cv2.INTER_LINEAR)
        mw = cv2.GaussianBlur(mw, (0, 0), 0.8 * S) * a
        body = cv2.warpAffine(gray if mode == 'gray' else real, A, (prev.w, prev.h), flags=cv2.INTER_LINEAR)
        prev.frames[i] = _blend_rgba(prev.frames[i], body, mw)
        prev.fg_extra[i] = np.maximum(prev.fg_extra.get(i, 0), mw)
        ys, xs = np.nonzero(mw > 0.01)
        if len(xs):
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            prev.sil_layer[i] = ((x0, y0, x1, y1), body[y0:y1, x0:x1].copy(), mw[y0:y1, x0:x1].copy())
    return True


def cutout_linger(prev, nxt, p):
    """B13 / B14 上一镜主体留在下一镜：主体抠像（取上一镜之后的真实连续画面，所以还在动）盖在下一镜开头，
    hold 帧后按 exit 离场：fade 淡出 / up 加速上飘（气球）/ down 下滑 / left 向左滑出（富士山下）/ squash 横向压扁（旷野 15.27 秒）/ shrink 缩小消失（接力）。"""
    n0 = len(prev.frames)
    first = _subject(prev, n0 - 1)
    if first is None: return False
    # frames = 主体在下一镜里停留的总帧数（含离场），离场占 exit_frames（默认 6）；也可直接写 hold
    total = max(8, int(p.get('frames', 14)))
    out = int(p.get('exit_frames', 6)) if 'hold' not in p else int(p.get('frames', 6))
    hold = int(p['hold']) if 'hold' in p else max(0, total - out)
    ex = p.get('exit', 'fade')
    c = _centroid(first[1]); bb = _bbox(first[1])
    for k in range(min(len(nxt.frames), hold + out)):
        sub = _subject(prev, n0 + k) if prev.post else None
        src, m = sub if sub is not None and k < len(prev.post) else first
        if k < hold:
            nxt.frames[k] = _paste(nxt.frames[k], src, m, None, 1.0, nxt, k)
            continue
        t = (k - hold + 1) / out
        A, a = None, 1.0
        if ex == 'fade': a = 1 - t
        elif ex == 'up': A = _aff(c[0], c[1], dy=-ease_in(t) * nxt.h * 1.1)
        elif ex == 'down': A = _aff(c[0], c[1], dy=ease_in(t) * nxt.h * 1.1)
        elif ex == 'left': A = _aff(c[0], c[1], dx=-ease_in(t) * (bb[2] + 10))
        elif ex == 'downleft': A = _aff(c[0], c[1], dx=-ease_in(t) * nxt.w * 0.8, dy=ease_in(t) * nxt.h * 0.6)
        elif ex == 'squash': A = _aff(bb[2], c[1], sx=max(0.01, 1 - t), sy=1.0)
        elif ex == 'shrink': A = _aff(c[0], c[1], max(0.01, 1 - ease_in(t)))      # 接力 10.2 秒：0.1 秒内缩小消失
        nxt.frames[k] = _paste(nxt.frames[k], src, m, A, a, nxt, k)
    return True


def fly_into(prev, nxt, p):
    """B15 主体抠图飞进下一镜（moment 5.43 秒）：上一镜最后 2 帧主体放大到 1.25 倍；切点后主体盖在下一镜上，
    顺时针转、缩小，飞向下一镜的主体（没抠到就飞向右上），5 帧内被「吸进去」。"""
    n0 = len(prev.frames)
    sub = _subject(prev, n0 - 1)
    if sub is None: return False
    src, m = sub
    c = _centroid(m)
    for j, i in enumerate(_tail(prev, 2)):
        prev.frames[i] = _paste(prev.frames[i], src, m, _aff(c[0], c[1], 1.12 + 0.13 * j), 1.0, prev, i)
    tgt = _good_subject(nxt, min(5, len(nxt.frames) - 1))
    tx, ty = _centroid(tgt[1]) if tgt is not None else (nxt.w * 0.72, nxt.h * 0.28)
    seq = [(1.25, 0, 0.0), (1.2, 8, 0.1), (0.7, 20, 0.45), (0.55, 35, 0.7), (0.3, 50, 0.9), (0.1, 60, 1.0)]
    for k, (s, r, mv) in enumerate(seq[:len(nxt.frames)]):
        A = _aff(c[0], c[1], s, rot=r, dx=(tx - c[0]) * mv, dy=(ty - c[1]) * mv)
        nxt.frames[k] = _paste(nxt.frames[k], src, m, A, 1.0 if k < 5 else 0.6, nxt, k)
    return True


def torn_freeze(prev, nxt, p):
    """B16 撕纸冻结 + 老电视关机（一年秋 3.57 秒、moment 4.2 秒）：上一镜主体（没抠到就取画面中间一块）带撕纸白边，
    原位贴进下一镜，静止 hold 帧；然后纵向压扁成线（5 帧，宽度略变）、变成白色细线、白线从两端往中间缩短（5 帧）。"""
    S = _S(prev); h, w = nxt.h, nxt.w
    last = prev.frames[-1]
    sub = _subject(prev, len(prev.frames) - 1)
    if sub is not None and p.get('area', 'subject') == 'subject':
        rect = sub[1]
    else:
        rect = np.zeros((h, w), np.float32)
        rect[int(h * 0.22):int(h * 0.68), int(w * 0.2):int(w * 0.8)] = 1
    rgb, a = _torn_sticker(last, rect, 13 * S, p.get('seed', 16))
    bb = _bbox(a); c = ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)
    hold = int(p.get('hold', 3))
    hs = [0.98, 0.83, 0.66, 0.17, 0.08, 0.02]; ws = [0.92, 0.9, 0.98, 0.79, 0.75, 0.79]
    line_w = [0.76, 0.6, 0.42, 0.24, 0.08]
    k = 0
    for _ in range(hold):
        if k >= len(nxt.frames): return True
        nxt.frames[k] = _blend_rgba(nxt.frames[k], rgb, a); k += 1
    for sy, sx in zip(hs, ws):
        if k >= len(nxt.frames): return True
        A = _aff(c[0], c[1], sx * 1.05, sy * 1.05)
        r2 = cv2.warpAffine(rgb, A, (w, h)); a2 = cv2.warpAffine(a, A, (w, h))
        nxt.frames[k] = _blend_rgba(nxt.frames[k], r2, a2); k += 1
    full_w = bb[2] - bb[0]
    for lw in line_w:
        if k >= len(nxt.frames): return True
        f = nxt.frames[k].copy()
        half = int(full_w * lw / 2); th = max(1, int(3 * S))
        cv2.rectangle(f, (int(c[0]) - half, int(c[1]) - th // 2), (int(c[0]) + half, int(c[1]) + th // 2), (255, 255, 255), -1)
        nxt.frames[k] = f; k += 1
    return True


def holo_intrude(prev, nxt, p):
    """B17 全息抠图闯入（moment 6.57 秒，16 帧）：上一镜主体盖在下一镜上，先是黑白横向像素拉丝（2 帧），
    再恢复原色加一圈 6-10px 镭射彩虹描边（5 帧，跟着轻微位移），然后内部换成全息液体纹理（3 帧）、被横向拉丝（2 帧），消失。"""
    S = _S(prev)
    n0 = len(prev.frames)
    sub = _subject(prev, n0 - 1)
    if sub is None: return False
    src, m = sub
    bb = _bbox(m)
    h, w = nxt.h, nxt.w

    def smear(img, chaos, rng):
        out = img.copy()
        ys = range(bb[1], bb[3] + 1)
        for y in ys:
            row = m[y] > 0.5
            if not row.any(): continue
            x0 = np.argmax(row) + int(rng.integers(0, max(1, int((bb[2] - bb[0]) * chaos))))
            x0 = min(x0, w - 1)
            out[y, :] = img[y, x0]
        return out
    rng = np.random.default_rng(p.get('seed', 17))
    plan = ['smear_gray', 'smear_gray2', 'edge', 'edge', 'edge', 'edge', 'edge', 'holo', 'holo', 'holo', 'holo_smear', 'holo_smear']
    for k, st in enumerate(plan[:len(nxt.frames)]):
        drift = _aff(0, 0, dx=k * 4 * S, dy=k * 2 * S)
        sv = cv2.warpAffine(src, drift, (w, h)); mv = cv2.warpAffine(m, drift, (w, h))
        if st.startswith('smear'):
            g = cv2.cvtColor(cv2.cvtColor(sv, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
            body = smear(g, 0.15 if st == 'smear_gray' else 0.6, rng)
            nxt.frames[k] = _paste(nxt.frames[k], body, mv, None, 1.0, nxt, k)
            continue
        if st.startswith('holo'):
            body = _holo(h, w, k * 0.12, seed=k)
            if st == 'holo_smear': body = smear(body, 0.5, rng)
        else:
            body = sv
        f = _paste(nxt.frames[k], body, mv, None, 1.0, nxt, k)
        er, ea = _rainbow_edge(mv, 8 * S, k * 0.1)
        nxt.frames[k] = _blend_rgba(f, er, ea)
    return True


def melt_sink(prev, nxt, p):
    """B18 水波融化下沉（moment 10.37 秒，17 帧）：上一镜主体留在原位，下沿约 15% 高度出现横向正弦波纹（像倒影融化），
    整体每帧下沉 2.5% 画高，波纹区随之上移吞掉更多，最后 2 帧半透明后消失。"""
    S = _S(prev); h, w = nxt.h, nxt.w
    n0 = len(prev.frames)
    sub = _subject(prev, n0 - 1)
    if sub is None: return False
    src, m = sub
    bb = _bbox(m); oh = bb[3] - bb[1]
    n = int(p.get('frames', 17))
    yy = np.arange(h, dtype=np.float32)[:, None]
    for k in range(min(n, len(nxt.frames))):
        dy = k * 0.025 * h
        A = _aff(0, 0, dx=0, dy=dy)
        sv = cv2.warpAffine(src, A, (w, h)); mv = cv2.warpAffine(m, A, (w, h))
        water = bb[3] + dy - oh * (0.15 + 0.6 * k / n)        # 波纹线：从下沿往上爬
        band = (yy > water).astype(np.float32)
        amp = 9 * S * band[:, 0]
        mapx = (np.arange(w, dtype=np.float32)[None, :] + amp[:, None] * np.sin(yy * 0.09 + k * 0.9)).astype(np.float32)
        mapy = np.repeat(yy, w, axis=1).astype(np.float32)
        sv = cv2.remap(sv, mapx, mapy, cv2.INTER_LINEAR); mv = cv2.remap(mv, mapx, mapy, cv2.INTER_LINEAR)
        mv = mv * (1 - band * 0.45)
        a = 1.0 if k < n - 2 else (0.5 if k == n - 2 else 0.0)
        nxt.frames[k] = _paste(nxt.frames[k], sv, mv, None, a, nxt, k)
    return True


def _inpaint(f, m):
    """把主体从画面里挖掉、用周围补背景（经典图像修补，不是生成）。在 1/3 分辨率修补再放大，只替换蒙版区域。"""
    h, w = f.shape[:2]
    sm = cv2.resize(f, (w // 3, h // 3)); mm = cv2.resize((m > 0.3).astype(np.uint8) * 255, (w // 3, h // 3))
    mm = cv2.dilate(mm, np.ones((5, 5), np.uint8))
    ip = cv2.inpaint(sm, mm, 7, cv2.INPAINT_TELEA)
    up = cv2.resize(ip, (w, h), interpolation=cv2.INTER_CUBIC)
    a = cv2.GaussianBlur(cv2.dilate((m > 0.3).astype(np.float32), np.ones((9, 9), np.uint8)), (0, 0), 3)[..., None]
    return (f * (1 - a) + up * a).astype(np.uint8)


def particles(prev, nxt, p):
    """B19 粒子消散（一年秋 5.7 秒，11 帧）：上一镜最后 11 帧里主体从一侧开始化成 2-4px 的颗粒，颜色取原像素，
    朝左上约 35° 飘散并拖出细线，原位置露出补好的背景，最后几帧只剩零星颗粒。"""
    S = _S(prev); h, w = prev.h, prev.w
    n = int(p.get('frames', 11))
    idx = _tail(prev, n)
    sub = _subject(prev, idx[0])
    if sub is None: return False
    rng = np.random.default_rng(p.get('seed', 19))
    _, m0 = sub
    ys, xs = np.nonzero(m0 > 0.5)
    N = min(len(xs), int(3500 * S))
    pick = rng.choice(len(xs), N, replace=False)
    px, py = xs[pick].astype(np.float32), ys[pick].astype(np.float32)
    col = prev.frames[idx[0]][ys[pick], xs[pick]].astype(np.float32)
    bb = _bbox(m0)
    # 从右上往左下依次释放
    key = ((px - bb[0]) / max(1, bb[2] - bb[0]) * 0.6 + (1 - (py - bb[1]) / max(1, bb[3] - bb[1])) * 0.4)
    rel = (1 - key) * (n * 0.55)
    ang = math.radians(p.get('angle', 215))
    sp = rng.uniform(10, 28, N) * S
    vx, vy = np.cos(ang) * sp + rng.normal(0, 3, N) * S, np.sin(ang) * sp + rng.normal(0, 3, N) * S
    sizes = rng.integers(2, 5, N)
    for j, i in enumerate(idx):
        f = prev.frames[i]
        m = prev.mask('subject', i)
        if m is None: m = m0
        bg = _inpaint(f, m)
        released = rel < j
        # 还没释放的部分保留原像素：按释放时间把蒙版逐步「吃掉」
        keep = np.zeros((h, w), np.float32)
        kk = ~released
        keep[py[kk].astype(int), px[kk].astype(int)] = 1
        keep = cv2.dilate(keep, np.ones((int(9 * S) | 1, int(9 * S) | 1), np.uint8)) * m
        out = (bg * (1 - keep[..., None]) + f * keep[..., None]).astype(np.uint8)
        age = np.clip(j - rel, 0, None)
        for q in np.nonzero(released)[0][::1]:
            x, y = px[q] + vx[q] * age[q], py[q] + vy[q] * age[q] * (1 + 0.05 * age[q])
            if not (0 <= x < w and 0 <= y < h) or age[q] > n * 0.9: continue
            a = max(0.0, 1 - age[q] / (n * 0.9))
            c = tuple(int(v) for v in (col[q] * a + out[int(y), int(x)] * (1 - a)))
            x2, y2 = int(x - vx[q] * 0.6), int(y - vy[q] * 0.6)
            cv2.line(out, (x2, y2), (int(x), int(y)), c, int(sizes[q]), cv2.LINE_AA)
        prev.frames[i] = out
    return True


def gold_burn(prev, nxt, p):
    """B19 金色粒子烧化（moment 21.07 秒）：切点时下一镜的前景主体出现，但主体以外仍是上一镜的画面；保持 5 帧后，
    上一镜那部分从中间起烧成金色发光颗粒、逐渐透明（10 帧），露出下一镜真实的背景。"""
    h, w = nxt.h, nxt.w
    last = prev.frames[-1]
    rng = np.random.default_rng(p.get('seed', 20))
    noise = cv2.GaussianBlur(rng.random((h // 8, w // 8)).astype(np.float32), (0, 0), 1.5)
    noise = cv2.resize(noise, (w, h))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.hypot((xx - w / 2) / w, (yy - h * 0.45) / h)
    field = dist * 0.7 + noise * 0.6
    field = (field - field.min()) / (field.max() - field.min())
    hold, burn = int(p.get('hold', 5)), int(p.get('frames', 10))
    for k in range(min(hold + burn, len(nxt.frames))):
        sub = _subject(nxt, k)
        fg = sub[1] if sub is not None else np.zeros((h, w), np.float32)
        thr = 0 if k < hold else (k - hold + 1) / burn
        old = (field >= thr).astype(np.float32) * (1 - fg)
        edge = np.clip(1 - np.abs(field - thr) / 0.05, 0, 1) * (1 - fg) * (thr > 0)
        f = nxt.frames[k].astype(np.float32)
        f = f * (1 - old[..., None]) + last.astype(np.float32) * old[..., None]
        f = f + edge[..., None] * np.array((255, 190, 80), np.float32) * 0.9
        sparks = (rng.random((h, w)) < 0.004 * edge) | ((rng.random((h, w)) < 0.0008) & (field < thr + 0.08) & (field > thr - 0.15))
        f[sparks] = (255, 230, 150)
        nxt.frames[k] = f.clip(0, 255).astype(np.uint8)
    return True


def shape_noise(prev, nxt, p):
    """B20 形状遮罩噪点（一年秋 7.0 秒）：上一镜最后一帧里的图形（主体，或画面里最大的深色图形）原位留在下一镜上，
    内部填满横向彩色噪点条（高 2-4px、长 10-60px，紫蓝品红为主），每帧刷新；第 7 帧变成高亮粉彩，第 8 帧稀疏一半，然后消失。"""
    S = _S(prev); h, w = nxt.h, nxt.w
    sub = _subject(prev, len(prev.frames) - 1)
    if sub is not None and p.get('shape', 'subject') == 'subject':
        m = (sub[1] > 0.5).astype(np.uint8)
    else:
        g = cv2.cvtColor(prev.frames[-1], cv2.COLOR_RGB2GRAY)
        d = (g < np.percentile(g, 12)).astype(np.uint8)
        d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n_, lab, st, _ = cv2.connectedComponentsWithStats(d, 8)
        if n_ <= 1: return False
        m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    rng = np.random.default_rng(p.get('seed', 21))
    pal_dark = np.array([(90, 60, 170), (60, 80, 200), (190, 50, 170), (60, 160, 90), (220, 200, 60), (230, 230, 240)], np.float32)
    for k in range(min(8, len(nxt.frames))):
        tex = np.zeros((h, w, 3), np.float32)
        y = 0
        while y < h:
            bh = int(rng.integers(2, 5) * S) or 1
            x = 0
            while x < w:
                bw = int(rng.integers(10, 61) * S) or 1
                pr = [0.25, 0.25, 0.25, 0.08, 0.08, 0.09]
                c = pal_dark[rng.choice(6, p=pr)]
                if k == 6: c = 0.4 * c + 0.6 * np.array((255, 225, 245))
                elif k == 0: c = c * 0.6
                tex[y:y + bh, x:x + bw] = c
                x += bw
            y += bh
        a = m.astype(np.float32)
        if k == 7: a = a * (rng.random((h, w)) < 0.5)
        nxt.frames[k] = _blend_rgba(nxt.frames[k], tex, a)
    return True


def flip_carry(prev, nxt, p):
    """B21 推近平面物体后翻转带进下一镜（旷野 7.17 秒）：上一镜最后 8 帧数码推近到主体（最多 2.1 倍）；切点后主体抠图原位盖上，
    第 2 帧闪掉 1 帧，然后略缩小漂移，绕竖轴翻转（宽度按 cos 变化，近处过曝、外缘白橙辉光），翻回正面时已缩到约 30% 落在下一镜主体上，
    停一会儿后再翻成发光竖条消失。"""
    S = _S(prev); h, w = prev.h, prev.w
    n0 = len(prev.frames)
    sub = _subject(prev, n0 - 1)
    if sub is None: return False
    src0, m0 = sub
    c = _centroid(m0); bb = _bbox(m0)
    zmax = min(2.1, 0.95 * min(w / max(1, bb[2] - bb[0]), h / max(1, bb[3] - bb[1])))
    zmax = max(1.0, zmax)
    pushed = None
    for j, i in enumerate(_tail(prev, 8)):
        z = 1 + (zmax - 1) * ease_in((j + 1) / 8)
        A = _aff(c[0], c[1], z, dx=(w / 2 - c[0]) * (z - 1) / max(zmax - 1, 1e-3), dy=(h / 2 - c[1]) * (z - 1) / max(zmax - 1, 1e-3))
        prev.frames[i] = cv2.warpAffine(prev.frames[i], A, (w, h), borderMode=cv2.BORDER_REFLECT101)
        if j == 7: pushed = A
    src = cv2.warpAffine(src0, pushed, (w, h)); m = cv2.warpAffine(m0, pushed, (w, h))
    cc = _centroid(m) or (w / 2, h / 2)
    tgt = _good_subject(nxt, min(10, len(nxt.frames) - 1))
    tx, ty = _centroid(tgt[1]) if tgt is not None else (w * 0.5, h * 0.62)
    glow_src = None

    def glowing(img, mm, amount):
        blur = cv2.GaussianBlur(img, (0, 0), 20 * S)
        g = 255 - (255 - img.astype(np.float32)) * (255 - blur.astype(np.float32) * amount) / 255
        g = g * (1 - amount * 0.3) + np.array((255, 235, 200), np.float32) * amount * 0.3
        mm2 = np.maximum(mm, cv2.GaussianBlur(mm, (0, 0), 12 * S) * amount)
        return g.clip(0, 255).astype(np.uint8), mm2
    # (缩放, 翻转角度, 往目标走的比例, 辉光, 透明度)
    seq = [(1.0, 0, 0, 0, 1), (1.0, 0, 0, 0, 0), (0.95, 0, 0.05, 0, 1), (0.92, 0, 0.1, 0, 1),
           (0.85, 40, 0.25, 0.4, 1), (0.6, 75, 0.5, 0.8, 1), (0.45, 88, 0.7, 1.0, 1), (0.35, 140, 0.9, 0.5, 1), (0.3, 180, 1.0, 0.2, 1)]
    seq += [(0.28, 180, 1.0, 0, 1)] * 6 + [(0.22, 210, 1.0, 0.6, 1), (0.15, 260, 1.0, 1.0, 1), (0.1, 270, 1.0, 1.0, 0.5)]
    for k, (s, ang, mv, gl, a) in enumerate(seq[:len(nxt.frames)]):
        if a == 0: continue
        sx = s * max(0.03, abs(math.cos(math.radians(ang))))
        A = _aff(cc[0], cc[1], sx, s, dx=(tx - cc[0]) * mv, dy=(ty - cc[1]) * mv)
        img, mm = (glowing(src, m, gl) if gl > 0 else (src, m))
        nxt.frames[k] = _paste(nxt.frames[k], img, mm, A, a, nxt, k)
    return True


def silhouette_cycle(prev, nxt, p):
    """C7 剪影色彩循环下沉（旷野 8.58 秒）：上一镜主体的剪影按原屏幕位置带进下一镜，每帧换一种填充
    （灰白金属竖纹 → 白灰横向拉丝 → 拉丝 → 蓝白双色），然后回到原色加白色细描边和外发光、略放大，最后 8 帧加速下沉淡出。"""
    S = _S(prev); h, w = nxt.h, nxt.w
    sub = _subject(prev, len(prev.frames) - 1)
    if sub is None: return False
    src, m = sub
    c = _centroid(m)
    gray = cv2.cvtColor(cv2.cvtColor(src, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    xx = np.arange(w)[None, :, None]
    metal = (gray.astype(np.float32) * 0.5 + 120 + 30 * np.sin(xx * 0.35)).clip(0, 255).astype(np.uint8)
    rows = np.repeat(gray[:, w // 2:w // 2 + 1], w, axis=1)
    smear = _mix(rows, (235, 235, 235), 0.4)
    duo = np.where(gray > 120, np.array((235, 240, 255), np.uint8), np.array((40, 80, 200), np.uint8)).astype(np.uint8)
    fills = [metal, smear, smear, duo]
    for k in range(min(4, len(nxt.frames))):
        nxt.frames[k] = _paste(nxt.frames[k], fills[k], m, None, 1.0, nxt, k)
    for j in range(11):
        k = 4 + j
        if k >= len(nxt.frames): break
        sink = ease_in(max(0, j - 3) / 8)
        A = _aff(c[0], c[1], 1.04, dy=sink * h * 0.45)
        a = 1.0 - sink * 0.9
        f = _paste(nxt.frames[k], src, m, A, a, nxt, k)
        mw = cv2.warpAffine(m, A, (w, h))
        er = np.full((h, w, 3), 255, np.uint8)
        ring = cv2.dilate((mw > 0.5).astype(np.uint8), np.ones((int(5 * S) | 1, int(5 * S) | 1), np.uint8)) - (mw > 0.5).astype(np.uint8)
        glow = cv2.GaussianBlur(ring.astype(np.float32), (0, 0), 4 * S) * 1.5 + ring
        nxt.frames[k] = _blend_rgba(f, er, np.clip(glow, 0, 1) * a)
    return True


REGISTRY = {
    'hard': None,
    'B1': dissolve, 'B2': dip_black, 'flash': flash_white, 'B3': glitch, 'B4': mosaic, 'B5': light_leak, 'B6': flash_pip,
    'B7': grid_flip, 'B8': vinyl, 'B9': window_reveal, 'B10': push_impact, 'B11': whip,
    'B12': subject_first, 'B13': cutout_linger, 'B14': cutout_linger, 'B15': fly_into, 'B16': torn_freeze,
    'B17': holo_intrude, 'B18': melt_sink, 'B19': particles, 'B19g': gold_burn, 'B20': shape_noise, 'B21': flip_carry,
    'B22': wipe, 'C4': silhouette_preview, 'C7': silhouette_cycle,
}
NAMES = {'B1': '叠化', 'B2': '黑场', 'flash': '闪白', 'B3': '数字故障', 'B4': '马赛克数据损坏', 'B5': '漏光', 'B6': '闪白+画中画',
         'B7': '九宫格翻牌', 'B8': '黑胶唱片圈入', 'B9': '窗口撑开', 'B10': '推镜冲击', 'B11': '甩镜', 'B12': '下一镜主体先入场',
         'B13': '前景保留换背景', 'B14': '主体留在下一镜', 'B15': '抠图飞进下一镜', 'B16': '撕纸冻结+关电视', 'B17': '全息抠图闯入',
         'B18': '水波融化下沉', 'B19': '粒子消散', 'B19g': '金色粒子烧化', 'B20': '形状遮罩噪点', 'B21': '推近翻转带入',
         'B22': '前景擦除', 'C4': '灰色人形预告', 'C7': '剪影变色下沉'}
# 每个转场的默认参数（模板或计划里写的覆盖它）
DEFAULTS = {'B13': dict(exit='left'), 'B14': dict(exit='fade')}
# 要用的蒙版：(上一镜要的, 下一镜要的)
NEEDS = {'B12': ((), ('subject',)), 'B13': (('subject',), ()), 'B14': (('subject',), ()), 'B15': (('subject',), ('subject',)),
         'B16': (('subject',), ()), 'B17': (('subject',), ()), 'B18': (('subject',), ()), 'B19': (('subject',), ()),
         'B19g': ((), ('subject',)), 'B20': (('subject',), ()), 'B21': (('subject',), ('subject',)), 'C4': ((), ('subject',)),
         'C7': (('subject',), ())}
# 没有蒙版时退回的转场
FALLBACK = {'B12': ('flash', 4), 'B13': ('B1', 6), 'B14': ('B1', 6), 'B15': ('B10', 0), 'B16': ('B16', 0), 'B17': ('B3', 9),
            'B18': ('B1', 8), 'B19': ('B1', 8), 'B19g': ('B1', 8), 'B20': ('B20', 0), 'B21': ('B10', 0), 'C4': ('hard', 0), 'C7': ('B1', 6)}
# 没有蒙版时直接用「画面中间一块 / 深色图形」继续做的转场
AREA_FALLBACK = {'B16': dict(area='rect'), 'B20': dict(shape='dark')}


def spec_of(spec):
    if not spec: return None
    return dict(DEFAULTS.get(spec.get('id'), {}), **spec)


def handles(spec):
    """(上一镜往后要多解几帧, 下一镜往前要多解几帧)。主体留在下一镜这类要用上一镜之后的真实画面，所以上一镜也要余量。"""
    spec = spec_of(spec)
    if not spec: return 0, 0
    fid = spec.get('id')
    if fid == 'B1': n = int(spec.get('frames', 8)) // 2 + 1; return n, n
    if fid in ('B13', 'B14'):
        n = int(spec['hold']) + int(spec.get('frames', 6)) if 'hold' in spec else max(8, int(spec.get('frames', 14)))
        return n, 0
    if fid == 'B6': return 4 + int(spec.get('hold', 12)), 0
    if fid == 'B9': return 0, int(spec.get('frames', 5))          # 切点前窗口里放下一镜入点之前的活动画面
    if fid == 'B12' and spec.get('after'):                          # 切点后旧背景继续用上一镜之后的真实画面
        return max(45, int(spec.get('frames', 16)), int(spec.get('carry', 0)), int((spec.get('bg_dissolve') or [0, 0])[1])) + 2, 0
    return 0, 0


def apply(spec, prev, nxt):
    """执行一个转场；主体蒙版没过质检、或函数返回 False（例如没抠到主体）时按 FALLBACK 换成不需要蒙版的转场。
    返回实际用的转场编号，退回时括号里写原因。"""
    spec = spec_of(spec)
    if not spec: return 'hard'
    fid = spec.get('id', 'hard')
    fn = REGISTRY.get(fid)
    if fn is None: return 'hard' if fid == 'hard' else f'{fid}(未实现，硬切)'
    why = None
    if fid in NEEDS:
        # 被抠走的那个主体：上一镜要主体的看上一镜最后一帧，否则看下一镜第一帧
        side, k = (prev, len(prev.frames) - 1) if 'subject' in NEEDS[fid][0] else (nxt, 0)
        why = subject_issue(side, k, **dict(QC_BY.get(fid, {}), **{q: spec[q] for q in QC if q in spec}))
    ok = False if why else fn(prev, nxt, spec)
    if ok is False:
        why = why or '没抠到主体'
        if fid in AREA_FALLBACK:
            ok2 = fn(prev, nxt, dict(spec, **AREA_FALLBACK[fid]))
            return f'{fid}({why}，用画面区域)' if ok2 is not False else f'{fid}→硬切（{why}）'
        fb, fr_ = FALLBACK.get(fid, ('hard', 0))
        if fb != 'hard':
            REGISTRY[fb](prev, nxt, dict(spec, id=fb, **({'frames': fr_} if fr_ else {})))
        return f'{fid}→{fb}（{why}）'
    return fid

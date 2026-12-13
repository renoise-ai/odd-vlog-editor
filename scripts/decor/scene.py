"""物体配包装 · 场景物体：D4 灯、D5 路牌红绿灯招牌、D6 圆形平面、D12 酒。

和开场同一套轨道接口（openers/base.py 的 Track）。每条轨道在 slot_ready 里自己找物体（开放词表检测 + SAM 抠图 + 跟踪），
找到才画；找不到在渲染日志里说一句「包装 Dx 中文名：……」，不按原片坐标硬贴。
帧号 fN 指原片第 N 帧（30fps，旷野是 60fps 记作 60fN），实测见 逐帧记录/ 各条笔记：
  D4 a3_autumn.md §4.5（镜 10 f260-f296）  D5 a6_wild.md §1.3、§4.12  D6 a4_moment.md §3.4（f79-f102）  D12 a5_fuji.md §3.9
尺寸一律按画面宽 W（3:4 画面，1080 宽）或所贴物体的尺寸归一化。
"""
import json, math, os, random, subprocess
from collections import deque
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from common import FPS, find_font
import props
import layers
import perceive
from openers.base import Track, interp_track, paste, ease_out
from layers import detect_frames as _detect, segment_frames as _segment, box_in as _box_iou_in, frames_key as _fkey, CACHE_DIR as CACHE
from openers.wild import hearts_face, _jelly, _line_blur


# ======================================================================
# 公共小工具
# ======================================================================

def _span(tk, ctx):
    """轨道在这个镜头位里覆盖的帧 [k0, k1)。"""
    k0 = max(0, min(ctx.n - 1, int(round((tk.t0 - ctx.s['t0']) * FPS))))
    k1 = max(k0 + 1, min(ctx.n, int(round((tk.t1 - ctx.s['t0']) * FPS))))
    return k0, k1


def _inside(b, m=0.01):
    return b[0] > m and b[1] > m and b[2] < 1 - m and b[3] < 1 - m


def _main_blob(m, r):
    """蒙版去掉细条和碎块（SAM 常顺着桌面纹理带出一条边），只留最大的一块。"""
    k = max(3, int(r)) | 1
    o = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(o, 8)
    if n <= 1: return m.astype(np.uint8)
    return (lab == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)


def _ransac_ellipse(pts, mask=None, iters=500, tol=0.04, seed=0):
    """轮廓点 RANSAC 拟合椭圆：只用和凸包重合的轮廓点（杯子压在上面造成的凹口不算），被挡住的那段直边自然落不到椭圆上；
    整块抠图要基本都在椭圆里（出界不超过 3%）。返回 (cv2 椭圆, 落在椭圆上的轮廓点比例)。"""
    pts = np.float32(pts); rng = np.random.default_rng(seed)
    hull = cv2.convexHull(pts)
    near = np.array([abs(cv2.pointPolygonTest(hull, (float(x), float(y)), True)) <= 1.5 for x, y in pts])
    pc = pts[near] if near.sum() >= 12 else pts
    ms = None
    if mask is not None:
        ys, xs = np.nonzero(mask)
        if len(xs): sel = rng.choice(len(xs), min(600, len(xs)), replace=False); ms = np.float32(np.stack([xs[sel], ys[sel]], 1))
    def resid(e, P):
        (cx, cy), (a, b), ang = e
        if a < 4 or b < 4: return None
        t = math.radians(ang); c, s_ = math.cos(t), math.sin(t)
        dx, dy = P[:, 0] - cx, P[:, 1] - cy
        return np.sqrt(((dx * c + dy * s_) / (a / 2)) ** 2 + ((-dx * s_ + dy * c) / (b / 2)) ** 2)
    best, best_in = None, 0
    for _ in range(iters):
        idx = rng.choice(len(pc), 6, replace=False)
        try: e = cv2.fitEllipse(pc[idx])
        except cv2.error: continue
        r = resid(e, pc)
        if r is None: continue
        tl = max(tol, 2.0 / (0.5 * min(e[1])))
        if ms is not None and (resid(e, ms) > 1 + tl).mean() > 0.03: continue
        k = int((np.abs(r - 1) < tl).sum())
        if k > best_in: best, best_in = e, k
    if best is None: return None, 0.0
    tl = max(tol, 2.0 / (0.5 * min(best[1])))
    sel = pc[np.abs(resid(best, pc) - 1) < tl]
    if len(sel) >= 6:
        e2 = cv2.fitEllipse(sel)
        if ms is None or (resid(e2, ms) > 1 + tl).mean() <= 0.03: best = e2
    r = resid(best, pc)
    return best, float((np.abs(r - 1) < tl).mean())


def _sim_track(frames, k0, k1, m0, max_pts=240):
    """只在蒙版 m0（第 k0 帧，0/1）范围里挑特征点逐帧光流跟踪，求相似变换（平移 + 旋转 + 等比缩放）。
    用于背景没纹理（天空）的物体：灯杆、灯头。返回 {k: 3×3 矩阵（第 k0 帧 → 第 k 帧）}。"""
    out = {k0: np.eye(3)}
    g0 = cv2.cvtColor(frames[k0], cv2.COLOR_RGB2GRAY)
    msk = cv2.dilate((m0 > 0).astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
    p = cv2.goodFeaturesToTrack(g0, max_pts, 0.01, 3, mask=msk)
    if p is None or len(p) < 6:
        for k in range(k0 + 1, k1): out[k] = np.eye(3)
        return out
    anc = p.reshape(-1, 2); cur = anc.copy(); A_anc = np.eye(3); M = np.eye(3); prev = g0
    for k in range(k0 + 1, k1):
        g = cv2.cvtColor(frames[k], cv2.COLOR_RGB2GRAY)
        if len(cur) >= 6:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, cur.astype(np.float32).reshape(-1, 1, 2), None, winSize=(21, 21), maxLevel=3)
            pb, st2, _ = cv2.calcOpticalFlowPyrLK(g, prev, p1, None, winSize=(21, 21), maxLevel=3)
            ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(pb.reshape(-1, 2) - cur, axis=1) < 1.0)
            anc, cur = anc[ok], p1.reshape(-1, 2)[ok]
        if len(cur) >= 6:
            Am, _ = cv2.estimateAffinePartial2D(anc, cur, method=cv2.RANSAC, ransacReprojThreshold=2.0)
            if Am is not None: M = np.vstack([Am, [0, 0, 1]]) @ A_anc
        out[k] = M.copy()
        if len(cur) < 25:                                  # 跟丢太多：在当前位置重新挑点，换锚点
            mk = cv2.warpAffine(msk, M[:2], (g.shape[1], g.shape[0]))
            np_ = cv2.goodFeaturesToTrack(g, max_pts, 0.01, 3, mask=mk)
            if np_ is not None and len(np_) >= 6: anc = np_.reshape(-1, 2); cur = anc.copy(); A_anc = M.copy()
        prev = g
    return out


def _quad_mats(quads, k0, k1):
    """plane_track 的四角 → {k: 3×3 单应（第 k0 帧 → 第 k 帧）}。"""
    q0 = np.float32(quads[k0])
    return {k: cv2.getPerspectiveTransform(q0, np.float32(quads[k])) for k in range(k0, k1)}


def _tp(M, pts):
    """3×3 矩阵变换点集 (N,2)。"""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    h = np.hstack([pts, np.ones((len(pts), 1))]) @ np.asarray(M, np.float64).T
    return h[:, :2] / h[:, 2:3]


def _mscale(M, xy):
    """矩阵在 xy 附近的等效缩放（单应取局部雅可比）。"""
    p = _tp(M, [xy, (xy[0] + 10, xy[1]), (xy[0], xy[1] + 10)])
    return float(math.sqrt(abs(np.cross(p[1] - p[0], p[2] - p[0])) / 100.0))


def _segs(ctx, k0, k1, box_px):
    """SAM2 从第 k0 帧给框（成片像素）一路抠到 k1，返回 {k: 0/1 uint8 蒙版}；没装识别环境返回 None。"""
    w, h = ctx.w, ctx.h
    b = [box_px[0] / w, box_px[1] / h, box_px[2] / w, box_px[3] / h]
    m = _segment(ctx.frames[k0:k1], [round(min(max(v, 0.0), 1.0), 4) for v in b])
    if m is None: return None
    return {k0 + i: (m[i] > 127).astype(np.uint8) for i in range(len(m))}


# ======================================================================
# D4 灯：一帧亮起暖光 + 黄色闪电符号，旁边藤蔓描线生长、茉莉花逐朵开（一年秋 镜 10 f260-f296，轨道 t0 = f265 灯亮那一帧）
# 合理化：墙上的灯 → 藤蔓按原片「蝴蝶」形状长在灯旁那块空墙上、带墙面投影；
#         立在杆上的路灯 → 藤蔓顺着灯杆往上缠、爬到灯头开花（灯头悬在天上，旁边没有墙可长）；
#         画面里没有灯 → 不画。
# ======================================================================

LAMP_LABELS = ['wall lamp', 'lamp', 'lantern', 'street lamp', 'pendant light', 'light bulb', 'ceiling light', 'chandelier']
LAMP_VOCAB = LAMP_LABELS + ['person', 'tree', 'building', 'window', 'sign']
STEM = (118, 150, 84)              # 藤茎颜色（原片实测 (110,140,80)，茎上受光处更亮），宽约 3px/972
STEM_HI = (172, 204, 118)          # 茎上沿的亮线、生长尖端
LEAF = (118, 158, 78)
GLASS = (255, 180, 90)             # 灯亮后灯罩玻璃的暖橙
LIT_GAIN = (2.35, 1.18, 0.25)      # 灯左下被照亮的墙/叶子：RGB (17,22,16) → (57,48,20)，按通道乘的增益
BOLT_Y = (252, 222, 30)            # 闪电黄（原片 (255,205,0) 一档，放大看偏柠檬黄）
# 闪电组（Z 形闪电 + 右上一根斜短线 + 下方一根横短线）的轮廓，单位 = 整组宽，量自 f266 放大帧
BOLT = [(0.045, 0.254), (0.357, 0.407), (0.393, 0.295), (0.884, 0.563), (0.848, 0.634), (0.441, 0.500), (0.414, 0.598), (0.0, 0.464)]
BOLT_SLASH = [(0.690, 0.050), (0.790, 0.0), (1.0, 0.355), (0.950, 0.375)]
BOLT_BAR = [(0.385, 0.740), (0.820, 0.775), (0.815, 0.810), (0.390, 0.825)]
BOLT_W = 0.70                      # 整组宽 / 灯头宽（原片整组 140px、灯罩 200px）；成片里夹在画宽 11%-13%
BOLT_MIN = 0.11                    # 闪电组最小宽 = 原片相对画面的宽（110px，画宽 11%）：灯头再小也按这个画，否则看不出
GLOW_MIN = 0.17                    # 暖光区最小直径 = 原片亮起的灯罩 + 光晕约占画宽 17%；灯头很小时光晕按这个尺寸铺
# 藤蔓生长进度（按总长）和花开时刻：相对灯亮帧 f265 的帧数。f260 已有一小段卷须，f269 两个闭环，f273 轮廓完整冒花苞，
# f275 顶上第一朵白花，f277-f283 每 2 帧多开 1 朵，f285-f295 开到 9-10 朵；每朵 3-4 帧从 0 放大到全尺寸
VINE_GROW = [(0, 0.22), (2, 0.38), (4, 0.60), (6, 0.80), (8, 0.94), (10, 1.0)]
FLOWER_T = [10, 12, 14, 16, 18, 20, 22, 25, 27, 29, 31]
BUD_T = 6
# 原片蝴蝶藤（f287 放大帧，单位 = 半个藤宽，原点 = 藤中心，x 向外离开灯、y 向下）。藤中心在灯头中心外侧 1.05、上方 0.6 个灯头宽
VINE_STROKES = [   # (点列, 生长窗口起止, 粗细倍数)
    ([(-0.98, 0.15), (-0.72, 0.09), (-0.40, 0.02), (-0.12, 0.03), (0.0, 0.04)], (0.0, 0.32), 1.15),          # 从灯边伸出来的主茎
    ([(0.0, 0.04), (-0.05, -0.25), (-0.06, -0.55), (-0.15, -0.85), (-0.24, -0.98)], (0.30, 0.78), 1.0),     # 往上到顶花
    ([(0.0, 0.04), (0.10, 0.45), (0.16, 0.78), (0.20, 0.95)], (0.32, 0.80), 1.0),                           # 往下
    ([(0.0, 0.04), (0.32, -0.08), (0.62, -0.12), (0.92, 0.02)], (0.34, 0.82), 0.9),                         # 右翼上沿
    ([(0.05, 0.10), (0.38, 0.18), (0.66, 0.22), (0.80, 0.06), (0.70, -0.04)], (0.40, 0.92), 0.8),           # 右翼下沿，收成闭环
    ([(-0.05, 0.12), (-0.30, 0.25), (-0.62, 0.24), (-0.86, 0.18)], (0.36, 0.86), 0.8),                      # 左翼下沿（和主茎合成闭环）
    ([(-0.10, -0.50), (-0.28, -0.62), (-0.36, -0.52), (-0.30, -0.44)], (0.55, 1.0), 0.6),                   # 左上卷须
    ([(0.12, 0.55), (0.30, 0.60), (0.36, 0.50), (0.28, 0.46)], (0.60, 1.0), 0.6),                           # 右下卷须
]
VINE_FLOWERS = [   # (x, y, 直径（藤宽的倍数）, 种类)；按开花先后排（顶上先开）
    (-0.24, -0.98, 0.120, 'open'), (-0.06, -0.55, 0.140, 'open'), (-0.12, -0.28, 0.150, 'open'), (0.20, 0.95, 0.120, 'open'),
    (-0.40, 0.25, 0.110, 'open'), (0.92, 0.02, 0.060, 'small'), (-0.86, 0.18, 0.050, 'small'), (0.16, 0.62, 0.100, 'bud'),
    (0.66, 0.22, 0.060, 'small'), (-0.72, 0.09, 0.070, 'bud'), (0.40, -0.10, 0.055, 'bud'),
]
VINE_SPAN = (1.9, 0.30, 0.45)      # 藤宽 = 1.9 个灯头宽，夹在画宽 30%-45%（原片 x 0.50-0.89 = 39%）


def jasmine(D, kind='open', seed=0):
    """写实茉莉：白色尖瓣（根部发灰绿）、细灰边、黄绿花心；kind = open 六瓣 / small 五瓣小花 / bud 闭合白花苞带绿萼。D = 直径像素。"""
    k = 4; S = max(8, int(D * k)) + 8; c = S / 2; R = D * k / 2
    rng = random.Random(seed)
    im = Image.new('RGBA', (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    if kind == 'bud':
        a = math.radians(rng.uniform(-35, 35))
        def rot(x, y): return (c + x * math.cos(a) - y * math.sin(a), c + x * math.sin(a) + y * math.cos(a))
        body = [rot(0.42 * R * math.sin(t) * (1 - 0.25 * math.cos(t)), -0.62 * R * math.cos(t) + 0.1 * R) for t in np.linspace(0, 2 * math.pi, 40)]
        d.polygon(body, fill=(246, 246, 238, 255), outline=(180, 184, 168, 255))
        d.polygon([rot(-0.30 * R, 0.30 * R), rot(0, 0.75 * R), rot(0.30 * R, 0.30 * R), rot(0, 0.48 * R)], fill=(120, 160, 80, 255))
        d.ellipse([c - 0.18 * R, c - 0.42 * R, c + 0.02 * R, c - 0.12 * R], fill=(255, 255, 255, 200))
        return im.resize((S // k, S // k), Image.LANCZOS)
    n = 6 if kind == 'open' else 5
    a0 = rng.uniform(0, 360); r0 = 0.10 * R
    shade = Image.new('L', (S, S), 0); ds = ImageDraw.Draw(shade)
    for i in range(n):
        a = math.radians(a0 + i * 360 / n + rng.uniform(-9, 9))
        L = R * rng.uniform(0.86, 1.0); Wd = (0.34 if kind == 'open' else 0.40) * R
        side = []
        for t in np.linspace(0, 1, 16):
            r = r0 + t * (L - r0); wdt = Wd * math.sin(math.pi * min(1.0, t * 1.08)) ** 0.75 * (1 - 0.4 * t)
            side.append((r, wdt))
        pts = [(r, wv) for r, wv in side] + [(r, -wv) for r, wv in side[::-1]]
        poly = [(c + r * math.cos(a) - wv * math.sin(a), c + r * math.sin(a) + wv * math.cos(a)) for r, wv in pts]
        d.polygon(poly, fill=(251, 251, 246, 255), outline=(176, 180, 164, 255))
        d.line([(c + r0 * math.cos(a), c + r0 * math.sin(a)), (c + 0.55 * L * math.cos(a), c + 0.55 * L * math.sin(a))], fill=(222, 224, 212, 255), width=max(1, k // 2))
        ds.polygon(poly, fill=255)
    # 花瓣根部压暗、带一点灰绿，像真花的厚度
    yy, xx = np.mgrid[:S, :S]
    rr = np.hypot(xx - c, yy - c) / R
    arr = np.array(im).astype(np.float32)
    g = np.clip(1 - rr / 0.45, 0, 1)[..., None] * (np.array(shade)[..., None] / 255)
    arr[..., :3] = arr[..., :3] * (1 - 0.22 * g) + np.float32([170, 185, 140]) * 0.22 * g
    im = Image.fromarray(arr.clip(0, 255).astype(np.uint8), 'RGBA'); d = ImageDraw.Draw(im)
    cr = 0.17 * R
    d.ellipse([c - cr, c - cr, c + cr, c + cr], fill=(200, 196, 92, 255))
    for j in range(7):
        t = j * 2 * math.pi / 7 + a0
        d.ellipse([c + 0.6 * cr * math.cos(t) - 0.25 * cr, c + 0.6 * cr * math.sin(t) - 0.25 * cr,
                   c + 0.6 * cr * math.cos(t) + 0.25 * cr, c + 0.6 * cr * math.sin(t) + 0.25 * cr], fill=(236, 198, 60, 255))
    return im.resize((S // k, S // k), Image.LANCZOS)


def bolt_group(gw, mirror=False):
    """闪电组贴图：黄色 Z 闪电 + 斜短线 + 横短线，黑描边约整组宽 2.6%（原片 3-4px/140px）。gw = 整组宽像素。"""
    k = 4; W_ = int(gw * k) + 24; H_ = int(gw * 0.86 * k) + 24
    im = Image.new('RGBA', (W_, H_), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    ow = max(3, int(0.026 * gw * k))
    for poly in (BOLT, BOLT_SLASH, BOLT_BAR):
        pts = [((1 - x if mirror else x) * gw * k + 12, y * gw * k + 12) for x, y in poly]
        d.polygon(pts, fill=(18, 16, 12, 255))
        # 黑边：多边形外扩一圈（画粗轮廓线）
        d.line(pts + [pts[0]], fill=(18, 16, 12, 255), width=2 * ow, joint='curve')
        for p in pts: d.ellipse([p[0] - ow, p[1] - ow, p[0] + ow, p[1] + ow], fill=(18, 16, 12, 255))
        d.polygon(pts, fill=BOLT_Y + (255,))
    return im.resize((W_ // k, H_ // k), Image.LANCZOS)


def _smooth(path, n_out, win=5):
    p = np.asarray(path, np.float64)
    if len(p) > win:
        ker = np.ones(win) / win
        p = np.stack([np.convolve(np.pad(p[:, i], (win // 2, win // 2), mode='edge'), ker, mode='valid') for i in range(2)], 1)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if seg[-1] < 1e-6: return np.repeat(p[:1], n_out, 0)
    s = np.linspace(0, seg[-1], n_out)
    return np.stack([np.interp(s, seg, p[:, i]) for i in range(2)], 1)


def _bezier_path(pts, n=60):
    """过控制点的平滑曲线（Catmull-Rom）。"""
    P = np.asarray(pts, np.float64)
    if len(P) < 3: return _smooth(P, n, 1)
    P = np.vstack([P[0] * 2 - P[1], P, P[-1] * 2 - P[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, 12, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(P[-2])
    return _smooth(out, n, 1)


class LampBloom(Track):
    """D4：灯一帧亮起（灯罩变暖橙带亮芯、灯下侧被照暖）+ 灯头外侧黄色闪电符号（每 2 帧抖 3-5px）+ 藤蔓描线生长、茉莉逐朵开。"""

    def __init__(self, spec, env):
        super().__init__(spec, env)
        self.st = None

    # ---------- 找灯、定灯头 ----------
    def _find(self, ctx, k0, k1):
        w, h = self.w, self.h
        det = _detect([ctx.frames[k0]], LAMP_VOCAB, conf=0.12)
        if det is None: return None, '没装识别环境'
        cands = [o for o in det[0] if o['label'] in LAMP_LABELS and o['conf'] >= 0.25 and (o['box'][2] - o['box'][0]) >= 0.012]
        if not cands: return None, '画面里没认出灯'
        # 灯头越大越好（远处只占 2% 画宽的小灯亮起来看不出是灯，光晕反而糊住旁边的景）：面积为主、置信度为辅
        cands.sort(key=lambda o: -(math.sqrt(layers._area(o['box'])) * (0.5 + o['conf'])))
        for o in cands:
            b = o['box']; bx = [b[0] * w, b[1] * h, b[2] * w, b[3] * h]
            bw, bh = bx[2] - bx[0], bx[3] - bx[1]
            tall = bh > 2.0 * bw
            segs = _segs(ctx, k0, k1, bx)
            head, mode, path = None, 'wall', None
            if segs is not None and segs[k0].sum() > 30:
                m0 = segs[k0]
                if tall:
                    head = self._head_from_mask(m0, bx)
                    if head is not None:
                        path = self._pole_path(m0, head)
                        if path is not None: mode = 'pole'
                if head is None:
                    ys, xs = np.nonzero(m0)
                    head = [xs.min(), ys.min(), xs.max() + 1, min(ys.max() + 1, ys.min() + 1.3 * (xs.max() - xs.min() + 1))] if tall else [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
            if head is None:
                head = [bx[0], bx[1], bx[2], bx[1] + 1.2 * bw] if tall else bx
            if head[0] < 0.01 * w or head[2] > 0.99 * w or head[1] < 0.005 * h or head[3] > 0.99 * h:
                continue                                    # 灯头被画面边切掉：亮起来也看不出是灯
            return dict(label=o['label'], conf=o['conf'], head=np.float64(head), mode=mode, path=path, segs=segs, box=bx), ''
        return None, '认出的灯头都被画面边切掉了'

    @staticmethod
    def _head_from_mask(m, bx):
        """立在杆上的灯：灯头比杆和灯臂粗。按距离变换取「比杆粗 1.7 倍」的像素，膨胀回原形，最靠上（灯头在上半截）的那块就是灯头；
        横幅、牌子比灯头靠下，不会被选中。"""
        ys, xs = np.nonzero(m)
        if not len(ys): return None
        dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        pole_r = max(1.5, float(np.percentile(dt[m > 0], 70)))
        core = (dt >= max(2.0, 1.7 * pole_r)).astype(np.uint8)
        r = int(math.ceil(1.7 * pole_r)) + 1
        blob = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) & m.astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(blob, 8)
        top = ys.min(); ext = ys.max() - top
        best = None
        for i in range(1, n):
            x, y, w_, h_, a_ = st[i]
            if a_ < 6 * pole_r * pole_r or y > top + 0.45 * ext: continue
            if best is None or y < best[1]: best = (x, y, x + w_, y + h_)
        return None if best is None else [float(v) for v in best]

    def _pole_path(self, m, head):
        """从灯头顺着灯臂、灯杆往下走的中心线（蒙版内测地距离），返回 (点列 自下而上, 每点杆粗)；走不出足够长返回 None。"""
        f = 4
        small = cv2.resize(m, (m.shape[1] // f, m.shape[0] // f), interpolation=cv2.INTER_NEAREST)
        small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        Hs, Ws = small.shape
        dist = np.full(small.shape, -1, np.int32)
        hx0, hy0, hx1, hy1 = [int(v / f) for v in head]
        q = deque()
        for y in range(max(0, hy0), min(Hs, hy1 + 1)):
            for x in range(max(0, hx0), min(Ws, hx1 + 1)):
                if small[y, x]: dist[y, x] = 0; q.append((y, x))
        while q:
            y, x = q.popleft()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < Hs and 0 <= xx < Ws and small[yy, xx] and dist[yy, xx] < 0:
                        dist[yy, xx] = dist[y, x] + 1; q.append((yy, xx))
        hw = head[2] - head[0]
        want = float(np.clip(6.5 * hw, 0.22 * self.w, 0.42 * self.w)) / f
        if dist.max() < 0.5 * want: return None
        cand = np.argwhere((dist > 0) & (np.abs(dist - min(want, dist.max())) <= 2))
        if not len(cand): return None
        y, x = cand[np.argmax(cand[:, 0])]                 # 同样远的点里取最靠下的（顺杆往下，不拐进横幅）
        path = [(x, y)]
        while dist[y, x] > 0:
            best = None
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < Hs and 0 <= xx < Ws and 0 <= dist[yy, xx] < dist[y, x]:
                        if best is None or dist[yy, xx] < dist[best]: best = (yy, xx)
            if best is None: break
            y, x = best; path.append((x, y))
        p = _smooth(np.float64(path) * f + f / 2, 90, 7)
        dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        # 灯杆贴着画面边（或出画）的那段不缠：藤蔓绕杆要占杆两侧，再加花径，贴边就被画框切掉一半。
        # 从灯头往下只留离画边够远的一段，剩下太短（不到想要长度的一半）就不走杆，退回长在灯旁空处
        R_ = float(np.percentile(dt[m > 0], 70)) + 0.05 * self.w          # 杆半径 + 缠绕幅度和花径
        inside = (p[:, 0] >= R_) & (p[:, 0] <= self.w - R_) & (p[:, 1] >= R_) & (p[:, 1] <= self.h - R_)
        out_ = np.nonzero(~inside)[0]
        if len(out_): p = p[out_.max() + 1:]
        if len(p) < 2 or float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) < 0.5 * want * f: return None
        p = _smooth(p, 90, 1)
        # 走到灯头底边就停：藤蔓缠到灯头下沿，花开在灯头周围
        thick = np.array([2 * dt[int(min(max(py, 0), m.shape[0] - 1)), int(min(max(px, 0), m.shape[1] - 1))] for px, py in p])
        thick = np.maximum(cv2.GaussianBlur(thick.reshape(-1, 1).astype(np.float32), (1, 9), 0).ravel(), 2.0)
        return p, thick

    # ---------- 布藤蔓：全部在第 k0 帧的成片坐标里 ----------
    def _layout(self, info, k0, frame):
        w, h = self.w, self.h
        hx0, hy0, hx1, hy1 = info['head']; hw = hx1 - hx0; hcx, hcy = (hx0 + hx1) / 2, (hy0 + hy1) / 2
        strokes, flowers, leaves = [], [], []
        if info['mode'] == 'pole':
            p, thick = info['path']                           # 自下而上
            L = len(p)
            tang = np.gradient(p, axis=0); tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-6)
            nrm = np.stack([-tang[:, 1], tang[:, 0]], 1)
            span = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
            pitch = max(4.5 * float(np.median(thick)), 0.045 * w)
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            ph = 2 * math.pi * s / pitch
            amp = 0.5 * thick + 0.004 * w
            helix = p + nrm * (amp * np.sin(ph))[:, None]
            front = np.cos(ph) > -0.15                         # 绕到杆后面的那段被杆挡住，只隐约看得见
            hp = _smooth(helix, 160, 1); fr = np.interp(np.linspace(0, L - 1, 160), np.arange(L), front.astype(float)) > 0.5
            pole_w = float(np.median(thick))
            strokes.append(dict(pts=hp, g=(0.0, 0.85), wid=float(np.clip(0.5 * pole_w / (0.0032 * w), 1.15, 2.2)), vis=fr))
            # 两三根从杆上岔出去的卷须
            rng = random.Random(3)
            for j, at in enumerate((0.35, 0.62, 0.86)):
                i = int(at * (len(hp) - 1)); base = hp[i]; t = tang[min(L - 1, int(at * (L - 1)))]
                side = 1 if j % 2 == 0 else -1
                n_ = np.array([-t[1], t[0]]) * side
                ln = 0.03 * w * rng.uniform(0.8, 1.2)           # 短卷须：从杆上伸出去打一个小卷
                ctrl = [base, base + n_ * 0.5 * ln + t * 0.2 * ln, base + n_ * 0.95 * ln + t * 0.45 * ln,
                        base + n_ * 0.75 * ln + t * 0.75 * ln, base + n_ * 0.55 * ln + t * 0.55 * ln, base + n_ * 0.68 * ln + t * 0.42 * ln]
                strokes.append(dict(pts=_bezier_path(ctrl, 50), g=(at * 0.85, min(1.0, at * 0.85 + 0.35)), wid=0.7, vis=None, base=base.copy()))
            # 花：全部压在灯具上——一朵坐在灯头顶上，其余簇在挨着灯头的灯臂上、再顺杆往下稀疏几朵（花心离杆中心线不超过 0.25 朵花径）；
            # 每朵记下它长在灯具上的锚点，逐帧查锚点还在不在灯的蒙版上，灯的那段出画或被挡，花跟着走、不留在半空
            fd = float(np.clip(1.0 * hw, 0.036 * w, 0.06 * w))
            flowers.append((hcx + 0.1 * hw, hy0 + 0.05 * fd, 0.85 * fd, 'open', (hcx, hy0 + 0.25 * (hy1 - hy0))))
            for at, sz, kd, off in ((0.97, 0.95, 'open', -0.22), (0.93, 0.7, 'bud', 0.25), (0.89, 0.85, 'open', 0.2), (0.84, 0.6, 'small', -0.25),
                                    (0.74, 0.8, 'open', 0.2), (0.62, 0.55, 'bud', -0.2), (0.50, 0.75, 'open', 0.2), (0.36, 0.55, 'small', -0.2), (0.20, 0.6, 'bud', 0.2)):
                ia = min(L - 1, int(at * (L - 1))); i = int(at * (len(hp) - 1)); tn = tang[ia]
                q = hp[i] + np.array([-tn[1], tn[0]]) * off * fd
                flowers.append((q[0], q[1], fd * sz, kd, tuple(p[ia])))
            for st_ in strokes[1:]:
                e = st_['pts'][-1]; flowers.append((e[0], e[1], fd * 0.55, 'small', tuple(st_['base'])))
            vspan = span
            side = -1.0 if hcx > p[0][0] else 1.0             # 杆在灯头左边 → 闪电放右边（side < 0 = 镜像）
            shadow = False
        else:
            # 墙上的灯：藤蔓长在灯外侧更空的那块墙上（左右哪边纹理少、离画边远）
            vw = float(np.clip(VINE_SPAN[0] * hw, VINE_SPAN[1] * w, VINE_SPAN[2] * w)); u = vw / 2
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)
            lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 2), cv2.CV_32F))
            best = None
            for side in (1.0, -1.0):
                cx, cy = hcx + side * (0.5 * hw + 0.55 * u), hcy - 0.6 * hw
                x0, x1, y0, y1 = int(cx - u), int(cx + u), int(cy - u), int(cy + u)
                room = min(x0, w - x1, y0, h - y1) / w
                busy = float(lap[max(0, y0):max(1, y1), max(0, x0):max(1, x1)].mean()) if x1 > 0 and x0 < w else 99
                score = busy - 40 * min(room, 0.0)
                if best is None or score < best[0]: best = (score, side, cx, cy, busy)
            _, side, cx, cy, busy = best
            cx = float(np.clip(cx, u * 0.9, w - u * 0.9)); cy = float(np.clip(cy, u * 0.9, h - u * 0.9))
            def P(x, y): return (cx + side * x * u, cy + y * u)
            for pts, g, wid in VINE_STROKES:
                strokes.append(dict(pts=_bezier_path([P(*q) for q in pts], 60), g=g, wid=wid, vis=None))
            for x, y, sz, kd in VINE_FLOWERS: flowers.append((*P(x, y), sz * vw, kd, None))
            vspan = vw
            sky = frame[int(max(0, cy - u)):int(cy + u), int(max(0, cx - u)):int(cx + u)].reshape(-1, 3).mean(0)
            shadow = not (sky.mean() > 150 and sky[2] > sky[0] + 10)     # 背后是天空就没有投影
        # 叶子：沿每根茎每隔一段交替长一片
        for si, st_ in enumerate(strokes):
            n_ = len(st_['pts'])
            for j, at in enumerate(np.arange(0.12, 0.95, 0.17 if st_['wid'] >= 1 else 0.3)):
                leaves.append((si, at, 1 if j % 2 else -1, (0.016 if st_['wid'] >= 1 else 0.011) * w))
        return dict(strokes=strokes, flowers=flowers, leaves=leaves, side=side, shadow=shadow, vspan=vspan)

    # ---------- 灯亮：改底片 ----------
    def _light(self, img, M, info, hm=None):
        w, h = self.w, self.h
        hx0, hy0, hx1, hy1 = info['head']; hw = hx1 - hx0
        c = _tp(M, [((hx0 + hx1) / 2, hy0 + 0.62 * (hy1 - hy0))])[0]
        s = _mscale(M, c); hw_ = hw * s
        sd = max(1.4 * hw_, 0.05 * w)                                  # 照亮旁边的范围（σ）
        sb = max(0.9 * hw_, min(GLOW_MIN / 3.4 * w, 2.2 * hw_))   # 光晕可见半径约 1.7σ：暖光区直径尽量到原片的 17% 画宽，但不超过灯头的 2 倍多（小灯不糊一大片）
        # 处理窗口要盖住两个高斯衰减到几乎为 0 的地方（4σ），否则窗口边上光还没退完，成片里是一块硬边方块
        R = int(4 * max(sd, sb) + 0.45 * hw_)
        x0, y0, x1, y1 = int(max(0, c[0] - R)), int(max(0, c[1] - R)), int(min(w, c[0] + R)), int(min(h, c[1] + R))
        if x1 <= x0 or y1 <= y0: return img
        f = img[y0:y1, x0:x1].astype(np.float32) / 255
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        lum = f.mean(axis=2, keepdims=True)
        # 灯光照到旁边（偏下方）：按通道乘增益，亮处少加（白天天空不至于烧白）
        spill = np.exp(-(((xx - c[0]) / sd) ** 2 + ((yy - c[1] - 0.45 * hw_) / sd) ** 2) / 2)[..., None]
        f = f * (1 + spill * np.float32(LIT_GAIN) * (1 - 0.8 * lum))
        # 柔光晕（滤色）
        bloom = np.exp(-(((xx - c[0]) / sb) ** 2 + ((yy - c[1]) / sb) ** 2) / 2)[..., None] * 0.42
        f = 1 - (1 - f) * (1 - bloom * np.float32([1.0, 0.66, 0.30]))
        # 灯罩玻璃：灯头下面 70% 变暖橙，保留玻璃的纹理明暗，正中一个亮芯
        if hm is None:
            hm = np.zeros((h, w), np.float32)
            q = _tp(M, [(hx0, hy0 + 0.3 * (hy1 - hy0)), (hx1, hy0 + 0.3 * (hy1 - hy0)), (hx1, hy1), (hx0, hy1)])
            cv2.fillConvexPoly(hm, q.astype(np.int32), 1.0)
        else:
            hm = hm.astype(np.float32).copy()
            ytop = _tp(M, [(0, hy0 + 0.3 * (hy1 - hy0))])[0][1]
            hm[:max(0, int(ytop))] = 0
        hm = cv2.GaussianBlur(hm, (0, 0), max(1.0, 0.04 * hw_))[y0:y1, x0:x1][..., None]
        tex = (lum - float(np.median(lum[hm[..., 0] > 0.5])) if (hm > 0.5).any() else lum * 0) * 0.9
        glass = np.clip(np.float32(GLASS) / 255 + tex, 0, 1)
        f = f * (1 - 0.85 * hm) + glass * 0.85 * hm
        # 灯罩整块再加一层暖色滤色提亮（小灯头光靠光晕撑不住，灯罩本身得一眼看出亮了）
        f = 1 - (1 - f) * (1 - hm * np.float32([1.0, 0.70, 0.36]) * 0.6)
        sc_ = max(0.22 * hw_, 0.0035 * w)
        core = np.exp(-(((xx - c[0]) / sc_) ** 2 + ((yy - c[1]) / sc_) ** 2) / 2)[..., None] * 0.8
        f = f * (1 - core) + np.float32([1.0, 0.90, 0.70]) * core
        out = img.copy(); out[y0:y1, x0:x1] = (f.clip(0, 1) * 255 + 0.5).astype(np.uint8)
        return out

    def slot_ready(self, ctx, rel):
        if rel != 0: return
        k0, k1 = _span(self, ctx)
        info, why = self._find(ctx, k0, k1)
        if info is None:
            print(f'包装 D4 灯：{why}，不画', flush=True); return
        # 杆上的灯背后多是天空，只在灯自己身上找特征点；墙上的灯跟墙面一起做平面跟踪
        mats = _sim_track(ctx.frames, k0, k1, info['segs'][k0]) if info['mode'] == 'pole' else None
        if mats is None:
            hx0, hy0, hx1, hy1 = info['head']; hw = hx1 - hx0; e = 1.6 * hw
            quads = layers.plane_track(ctx.frames, [(hx0 - e, hy0 - e), (hx1 + e, hy0 - e), (hx1 + e, hy1 + e), (hx0 - e, hy1 + e)], k0)
            mats = _quad_mats(quads, k0, k1)
        lay = self._layout(info, k0, ctx.frames[k0])
        for k in range(k0, k1):
            hm = None
            if info['segs'] is not None and k in info['segs']:
                hx0, hy0, hx1, hy1 = info['head']; box = np.zeros((self.h, self.w), np.uint8)
                q = _tp(mats[k], [(hx0 - 2, hy0 - 2), (hx1 + 2, hy0 - 2), (hx1 + 2, hy1 + 2), (hx0 - 2, hy1 + 2)])
                cv2.fillConvexPoly(box, q.astype(np.int32), 1)
                hm = info['segs'][k] * box
                if hm.sum() < 0.3 * (hx1 - hx0) * (hy1 - hy0): hm = None
            ctx.frames[k] = self._light(ctx.frames[k], mats[k], info, hm)
        hx0, hy0, hx1, hy1 = info['head']; hw = hx1 - hx0
        gw = float(np.clip(BOLT_W * hw, BOLT_MIN * self.w, 0.13 * self.w))
        mirror = lay['side'] < 0
        # 闪电组：原片整组中心 ≈ 灯头左边沿、比灯头中心低 0.125 个灯头宽，右端压进灯头 0.35 个灯头宽
        if not mirror: bc = (hx0 + 0.35 * min(hw, gw) - 0.5 * gw, (hy0 + hy1) / 2 + 0.125 * hw)
        else: bc = (hx1 - 0.35 * min(hw, gw) + 0.5 * gw, (hy0 + hy1) / 2 + 0.125 * hw)
        bc = (float(np.clip(bc[0], 0.5 * gw + 0.02 * self.w, self.w - 0.5 * gw - 0.02 * self.w)), bc[1])   # 灯贴着画边时闪电往灯头上挪，不出画
        # 杆上的灯：逐帧用 SAM 抠出的灯具蒙版当藤蔓的「附着区」——藤茎、叶、卷须只在灯具外扩一圈里画，花只在锚点还落在灯具上时画；
        # 蒙版这一帧丢了（面积不到首帧在画内那部分的 1/4）就用首帧蒙版跟着运动变换过来顶上
        clip, anc = {}, {}
        if info['mode'] == 'pole' and info['segs'] is not None:
            p_, thick_ = info['path']; pw = float(np.median(thick_))
            r_clip = int(0.5 * float(np.max(thick_)) + 0.05 * self.w); r_anc = int(0.5 * pw + 0.008 * self.w)
            m0 = info['segs'][k0].astype(np.uint8)
            for k in range(k0, k1):
                mk = info['segs'].get(k)
                m0k = cv2.warpPerspective(m0, mats[k], (self.w, self.h), flags=cv2.INTER_NEAREST)
                if mk is None or mk.sum() < 0.25 * max(1, m0k.sum()): mk = m0k
                mk = mk.astype(np.uint8)
                clip[k] = cv2.dilate(mk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_clip + 1,) * 2))
                anc[k] = cv2.dilate(mk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_anc + 1,) * 2))
        self.st = dict(info=info, mats=mats, lay=lay, k0=k0, k1=k1, bolt=bolt_group(gw, mirror), bc=bc, spr={}, clip=clip, anc=anc)
        where = {'pole': '顺着灯杆往上缠到灯头', 'wall': '长在灯' + ('右' if lay['side'] > 0 else '左') + '侧的空墙上' + ('，带墙面投影' if lay['shadow'] else '（背后是天空，不加投影）')}[info['mode']]
        print(f"包装 D4 灯：认出{info['label']}（{info['conf']:.2f}），灯头宽 {hw / self.w:.0%} 画宽；灯一帧亮起 + 闪电符号；藤蔓{where}，"
              f"共 {len(lay['flowers'])} 朵花", flush=True)

    def _sprite(self, kind, D, seed):
        key = (kind, int(round(D / 2)) * 2, seed % 5)
        if key not in self.st['spr']: self.st['spr'][key] = jasmine(key[1], kind, seed % 5)
        return self.st['spr'][key]

    def draw(self, ctx, rel, k, t, top, behind):
        if rel != 0 or self.st is None: return
        st = self.st; w, h = self.w, self.h
        if not (st['k0'] <= k < st['k1']): return
        M = st['mats'][k]; f = (t - self.t0) * FPS; lay = st['lay']
        # 闪电：每 2 帧换一个抖动位置（3-5px/1080）
        rng = random.Random(int(f) // 2 * 7 + 1)
        bc = _tp(M, [st['bc']])[0] + np.array([rng.uniform(-1, 1), rng.uniform(-1, 1)]) * 0.004 * w
        paste(top, st['bolt'], tuple(bc), sx=_mscale(M, st['bc']), sy=_mscale(M, st['bc']))
        # 藤蔓 + 叶 + 花画在局部画布上（2 倍超采样），再整体加投影贴上
        g = interp_track(VINE_GROW, f)
        allp = np.vstack([s_['pts'] for s_ in lay['strokes']] + [np.array([[fl[0], fl[1]] for fl in lay['flowers']])])
        tp = _tp(M, allp); pad = 0.06 * w
        bx0, by0 = int(max(0, tp[:, 0].min() - pad)), int(max(0, tp[:, 1].min() - pad))
        bx1, by1 = int(min(w, tp[:, 0].max() + pad)), int(min(h, tp[:, 1].max() + pad))
        if bx1 <= bx0 or by1 <= by0: return
        K = 2
        cv_ = Image.new('RGBA', ((bx1 - bx0) * K, (by1 - by0) * K), (0, 0, 0, 0)); d = ImageDraw.Draw(cv_)
        sc = _mscale(M, allp.mean(0))
        def loc(p): return [((x - bx0) * K, (y - by0) * K) for x, y in p]
        base_w = 0.0032 * w * sc * K
        for si, s_ in enumerate(lay['strokes']):
            g0, g1 = s_['g']; u = min(1.0, max(0.0, (g - g0) / max(1e-6, g1 - g0)))
            n = int(u * (len(s_['pts']) - 1))
            if n < 1: continue
            pts = _tp(M, s_['pts'][:n + 1]); wd = max(1, int(base_w * s_['wid']))
            vis = s_['vis']
            runs = [(0, n + 1)] if vis is None else []
            if vis is not None:
                i = 0
                while i <= n:
                    if vis[i]:
                        j = i
                        while j <= n and vis[j]: j += 1
                        runs.append((i, j)); i = j
                    else: i += 1
            if vis is not None:                             # 绕到杆后面的那段：细、暗、半透明
                d.line(loc(pts), fill=(70, 92, 52, 110), width=max(1, int(0.6 * wd)), joint='curve')
            for a, b in runs:
                if b - a < 2: continue
                seg = loc(pts[a:b])
                d.line(seg, fill=STEM + (255,), width=wd, joint='curve')
                d.line([(x - 0.3 * wd, y - 0.3 * wd) for x, y in seg], fill=STEM_HI + (200,), width=max(1, wd // 3))
            if u < 1:                                      # 生长尖端：一颗浅绿小芽
                x, y = loc(pts[-1:])[0]; r = 0.9 * wd
                d.ellipse([x - r, y - r, x + r, y + r], fill=STEM_HI + (255,))
        for si, at, side, sz in lay['leaves']:
            s_ = lay['strokes'][si]; g0, g1 = s_['g']; u = (g - g0) / max(1e-6, g1 - g0)
            if u < at + 0.05: continue
            grow = min(1.0, (u - at - 0.05) / 0.15)
            i = int(at * (len(s_['pts']) - 1)); p0, p1 = s_['pts'][i], s_['pts'][min(i + 2, len(s_['pts']) - 1)]
            tdir = (p1 - p0) / (np.linalg.norm(p1 - p0) + 1e-6); nrm = np.array([-tdir[1], tdir[0]]) * side
            L = sz * grow * sc; dirv = nrm * 0.8 + tdir * 0.6; dirv /= np.linalg.norm(dirv)
            q = _tp(M, [p0])[0]; tip = q + dirv * L; mid = q + dirv * L * 0.5; pv = np.array([-dirv[1], dirv[0]]) * L * 0.28
            d.polygon(loc([q, mid + pv, tip, mid - pv]), fill=LEAF + (255,))
            d.line(loc([q, tip]), fill=(95, 130, 62, 255), width=max(1, K // 2))
        # 藤茎和叶只留在灯具附着区里：灯的那段出画、被挡，长在上面的藤蔓跟着没，不会悬在半空
        clip = st['clip'].get(k)
        if clip is not None:
            cm = cv2.resize(clip[by0:by1, bx0:bx1].astype(np.float32), (cv_.width, cv_.height), interpolation=cv2.INTER_LINEAR)
            arr = np.array(cv_); arr[..., 3] = (arr[..., 3] * cm).astype(np.uint8); cv_ = Image.fromarray(arr, 'RGBA'); d = ImageDraw.Draw(cv_)
        anc = st['anc'].get(k)
        # 花苞小绿点（f271-f273 沿线冒出）、花逐朵开
        order = list(range(len(lay['flowers'])))
        for j in order:
            x, y, D, kd, ap = lay['flowers'][j]
            ft = FLOWER_T[j] if j < len(FLOWER_T) else FLOWER_T[-1] + 2 * (j - len(FLOWER_T) + 1)
            if f < BUD_T: continue
            if anc is not None and ap is not None:          # 锚点在画内却不在灯具上（被挡 / 蒙版没覆盖）→ 不画；锚点出画 → 照画，花跟着滑出去
                a = _tp(M, [ap])[0]; ax, ay = int(round(a[0])), int(round(a[1]))
                if 0 <= ax < w and 0 <= ay < h and not anc[ay, ax]: continue
            q = _tp(M, [(x, y)])[0]
            if f < ft:
                r = 0.10 * D * sc * K
                xq, yq = loc([q])[0]; d.ellipse([xq - r, yq - r, xq + r, yq + r], fill=(150, 185, 95, 255))
                continue
            z = ease_out(min(1.0, (f - ft + 1) / 3.5), 2)
            spr = self._sprite(kd, D * sc * K, j)
            if z < 1: spr = spr.resize((max(1, int(spr.width * z)), max(1, int(spr.height * z))), Image.LANCZOS)
            xq, yq = loc([q])[0]
            cv_.alpha_composite(spr, (int(xq - spr.width / 2), int(yq - spr.height / 2)))
        img = cv_.resize((bx1 - bx0, by1 - by0), Image.LANCZOS)
        if lay['shadow']:
            sh_, pad_ = props.drop_shadow(img, blur=max(1, int(0.0035 * w)), offset=(int(0.008 * w), int(0.010 * w)), opacity=0.38)
            paste(top, sh_, (bx0 - pad_, by0 - pad_), anchor=(0, 0))
        else:
            top.alpha_composite(img, (bx0, by0))


# ======================================================================
# D5 红绿灯、路牌、招牌：emoji 盖住牌面（旷野 镜 2：🥰 飞来盖住圆形禁令牌，下方文字不挡），或配三根白色强调线（旷野 4.12）
# 合理化：牌面大小合适（画宽 4.5%-35%）的交通标志 → 盖；太小的牌子、带字的招牌、红绿灯本身 → 不盖，配强调线指着它；
#         emoji 从离牌子远的那一侧飞进来（2 帧 + 单侧拖影），落定约 2% 过冲，之后贴着牌子果冻蠕动、跟着牌子走；
#         站在牌子前面的人照样挡住 emoji。
# ======================================================================

SIGN_COVER = ['traffic sign', 'road sign', 'stop sign', 'street sign']
SIGN_LINES = ['shop sign', 'signboard', 'billboard', 'neon sign', 'traffic light']
SIGN_VOCAB = SIGN_COVER + SIGN_LINES + ['person', 'car', 'tree', 'building', 'window']
EMO_D = (1.12, 0.10, 0.22)          # emoji 宽 = 牌面宽 × 1.12，夹在画宽 10%-22%（原片 225px/1080 = 20.8%）
TRI_LEN = (0.03, 0.13, 12)          # 强调线最长那根：切入时 3% 画宽，12 帧长到 13%（旷野 f1028-f1040）
TRI_FAN = ((-38, 1.0), (0, 0.82), (36, 0.70))   # 三根三角的扇形偏角和长度比


def _tri_lines(L, base_w, outline, ang_deg, jit, rng):
    """一根白色细长三角（尖朝目标），黑描边，返回贴图和尖端在贴图里的位置。L = 长度，ang = 尖指向的方向（度，画面坐标）。"""
    k = 3; S = int((L + 4 * outline) * 2 * k) + 8; c = S / 2
    im = Image.new('RGBA', (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    a = math.radians(ang_deg); ux, uy = math.cos(a), math.sin(a); nx, ny = -uy, ux
    tip = (c, c); bm = (c - ux * L * k, c - uy * L * k)
    pts = [tip, (bm[0] + nx * base_w * k / 2, bm[1] + ny * base_w * k / 2), (bm[0] - nx * base_w * k / 2, bm[1] - ny * base_w * k / 2)]
    pts = [(x + rng.uniform(-jit, jit) * k, y + rng.uniform(-jit, jit) * k) for x, y in pts]
    ow = max(2, int(outline * k))
    d.line(pts + [pts[0]], fill=(16, 16, 16, 255), width=2 * ow, joint='curve')
    for p in pts: d.ellipse([p[0] - ow, p[1] - ow, p[0] + ow, p[1] + ow], fill=(16, 16, 16, 255))
    d.polygon(pts, fill=(255, 255, 255, 255))
    return im.resize((S // k, S // k), Image.LANCZOS)


class SignEmoji(Track):
    """D5：路牌被动态 🥰 盖住（飞入 + 过冲 + 果冻蠕动 + 跟踪），或给招牌/红绿灯配三根白色强调线。spec 可写 mode: cover / lines 强制分支。"""

    def __init__(self, spec, env):
        super().__init__(spec, env)
        self.st = None

    def slot_ready(self, ctx, rel):
        if rel != 0: return
        w, h = self.w, self.h
        k0, k1 = _span(self, ctx)
        det = _detect([ctx.frames[k0]], SIGN_VOCAB, conf=0.12)
        if det is None:
            print('包装 D5 红绿灯路牌招牌：没装识别环境，不画', flush=True); return
        objs = det[0]
        force = self.spec.get('mode')
        cover = [o for o in objs if o['label'] in SIGN_COVER and o['conf'] >= 0.25 and _inside(o['box'])
                 and 0.045 <= o['box'][2] - o['box'][0] <= 0.35]
        lines = [o for o in objs if (o['label'] in SIGN_LINES and o['conf'] >= 0.3 or o['label'] in SIGN_COVER and o['conf'] >= 0.3)
                 and _inside(o['box'], 0.0) and o['box'][2] - o['box'][0] >= 0.012]
        pick, mode = None, None
        if cover and force != 'lines':
            pick, mode = max(cover, key=lambda o: o['conf'] * math.sqrt(layers._area(o['box']))), 'cover'
        elif lines and force != 'cover':
            pick, mode = max(lines, key=lambda o: o['conf'] * math.sqrt(layers._area(o['box']))), 'lines'
        if pick is None:
            print('包装 D5 红绿灯路牌招牌：画面里没有能贴的牌子（交通标志、招牌、红绿灯都没认出），不画', flush=True); return
        b = pick['box']; bx = [b[0] * w, b[1] * h, b[2] * w, b[3] * h]; bw, bh = bx[2] - bx[0], bx[3] - bx[1]
        # 牌面：方牌下面带一行字（原片禁令牌 + 「20:00-次日7:00」）时，盖上面那块正方形，字露在外面
        if mode == 'cover' and bh > 1.35 * bw: face = (bx[0] + bw / 2, bx[1] + bw / 2, bw)
        else: face = ((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2, max(bw, min(bh, 1.3 * bw)) if mode == 'cover' else max(bw, bh))
        e = 0.25 * max(bw, bh)
        quads = layers.plane_track(ctx.frames, [(bx[0] - e, bx[1] - e), (bx[2] + e, bx[1] - e), (bx[2] + e, bx[3] + e), (bx[0] - e, bx[3] + e)], k0)
        mats = _quad_mats(quads, k0, k1)
        st = dict(mode=mode, face=face, mats=mats, k0=k0, k1=k1, label=pick['label'])
        if mode == 'cover':
            D = float(np.clip(EMO_D[0] * face[2], EMO_D[1] * w, EMO_D[2] * w))
            side = -1 if face[0] > w / 2 else 1               # 从离牌子远的那一侧飞进来
            st.update(D=D, start=(face[0] + side * 0.39 * w, face[1] - 0.05 * D))
            # 站在牌子前面（脚在画面下部、离镜头近）的人：抠出来盖回 emoji 上面
            rect = [face[0] - 0.65 * D, face[1] - 0.8 * D, face[0] + 0.65 * D, face[1] + 0.8 * D]
            occ = [o for o in objs if o['label'] == 'person' and o['conf'] >= 0.3 and o['box'][3] > 0.85
                   and _box_iou_in([rect[0] / w, rect[1] / h, rect[2] / w, rect[3] / h], o['box']) > 0.02][:2]
            for o in occ:
                sg = _segs(ctx, k0, k1, [o['box'][0] * w, o['box'][1] * h, o['box'][2] * w, o['box'][3] * h])
                if sg is None: continue
                for k, m in sg.items():
                    mf = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.2 * self.S)
                    ctx.fg_extra[k] = mf if k not in ctx.fg_extra else np.maximum(ctx.fg_extra[k], mf)
            print(f"包装 D5 红绿灯路牌招牌：{pick['label']}（{pick['conf']:.2f}）牌面宽 {face[2] / w:.0%} 画宽 → 🥰 从{'左' if side < 0 else '右'}侧飞来盖住牌面，"
                  f"emoji 宽 {D / w:.0%}" + (f"，{len(occ)} 个人站在牌子前面挡住它" if occ else ''), flush=True)
        else:
            # 三根三角排在目标朝画面中间、更空的那一侧
            cx, cy = face[0], face[1]
            ang = math.degrees(math.atan2(h * 0.45 - cy, w * 0.5 - cx)) if math.hypot(w * 0.5 - cx, h * 0.45 - cy) > 0.08 * w else -150.0
            st.update(fan=ang, r=0.5 * face[2] * 0.75 + 0.012 * w)
            print(f"包装 D5 红绿灯路牌招牌：{pick['label']}（{pick['conf']:.2f}）宽 {bw / w:.0%} 画宽，"
                  f"{'牌子太小盖不住' if pick['label'] in SIGN_COVER else '不遮招牌字/红绿灯'} → 三根白色强调线指着它", flush=True)
        self.st = st

    def draw(self, ctx, rel, k, t, top, behind):
        st = self.st
        if rel != 0 or st is None or not (st['k0'] <= k < st['k1']): return
        w, h = self.w, self.h
        j = int(round((t - self.t0) * FPS)); M = st['mats'][k]
        fx, fy, fw = st['face']; c = _tp(M, [(fx, fy)])[0]; s = _mscale(M, (fx, fy))
        if st['mode'] == 'cover':
            D = st['D'] * s
            f60 = 50 + 2 * j
            if f60 > 82: f60 = 82 - abs((f60 - 82) % 58 - 29)          # 动画放完后在 53-82 之间来回播，表情一直在动
            jel = _jelly(hearts_face(f60, D, rim=0.07), t * 1.2)
            out_k = st['k1'] - 1 - k
            end_mid = self.t1 < ctx.s['t1'] - 1.5 / FPS                # 轨道在镜头中间结束：最后 3 帧缩没，不硬切
            if j < 2:
                u, sc = [(0.54, 0.45), (0.95, 0.77)][j]
                p = (st['start'][0] + (c[0] - st['start'][0]) * u, st['start'][1] + (c[1] - st['start'][1]) * u)
                img = jel.resize((max(1, int(jel.width * sc)), max(1, int(jel.height * sc))), Image.BILINEAR)
                L = [0.6, 0.35][j] * D * sc; vx, vy = c[0] - st['start'][0], c[1] - st['start'][1]; vn = math.hypot(vx, vy) or 1
                paste(behind, _line_blur(img, vx / vn * L, vy / vn * L, one_sided=True), p)
            else:
                over = 1 + 0.02 * math.exp(-(j - 2) / 2)
                if end_mid and out_k < 3: over *= [0.25, 0.6, 0.9][out_k]
                paste(behind, jel, tuple(c), sx=over, sy=over)
        else:
            rng = random.Random(j * 13 + 5)
            L0, L1, nfr = TRI_LEN
            grow = ease_out(min(1.0, (j + 1) / nfr), 2)
            Lmax = (L0 + (L1 - L0) * grow) * w * min(1.0, max(0.6, fw / (0.12 * w)))
            for dang, ratio in TRI_FAN:
                a = math.radians(st['fan'] + dang)
                r = st['r'] * s
                tip = (c[0] + math.cos(a) * r, c[1] + math.sin(a) * r)
                L = Lmax * ratio
                img = _tri_lines(L, 0.38 * L, 0.0031 * w, st['fan'] + dang + 180, 0.0012 * w, rng)
                paste(top, img, tip)


# ======================================================================
# D6 圆形平面（唱盘、杯垫、盘子、圆桌）：圆形图案按透视从中心扩散铺满，落拍缩到 88% 再回弹（moment 镜 D f79-f102，轨道 t0 = f81）
# 合理化：认出杯垫/盘子/唱片/圆桌，SAM 抠出来拟合椭圆（圆的透视），图案按这个椭圆压扁、跟着平面跟踪走；
#         放在上面的杯子、伸进来的手挡在图案前面；图案按底下平面的明暗加一层光影，像真的印在上面。
#         图案 = 代码画的「画胶唱片」：藏青黑胶纹 + 中间用户自己素材里的一帧 + 名字立体字 + 青海波浪纹 + 雪点（原片是 Karry 周边圆盘）。
# ======================================================================

PLATE_LABELS = ['vinyl record', 'record player', 'turntable', 'coaster', 'plate', 'saucer', 'round table', 'tray']
PLATE_VOCAB = PLATE_LABELS + ['cup', 'mug', 'glass', 'bottle', 'hand', 'person', 'phone', 'book']
OCCLUDERS = ['cup', 'mug', 'glass', 'bottle', 'hand', 'phone', 'book']
# 图案直径占圆盘的比例（相对 f81 的帧数）：f81 12% → f86 90% 6 帧缓出，f87-91 100-103%，f92（拍点）缩到 88% 停到 f97，f98-100 回到 100%，f101 再缩到 90%
SPREAD = [(0, 0.12), (1, 0.30), (2, 0.45), (3, 0.62), (4, 0.78), (5, 0.90), (6, 1.00), (8, 1.03), (10, 1.02), (11, 0.88), (16, 0.88),
          (17, 0.95), (18, 1.0), (19, 1.0), (20, 0.90), (21, 0.90)]
NAVY = (16, 26, 58)


def picture_disc(D, photo=None, name='ODD', seed=5):
    """画胶唱片图案（RGBA，D×D）：藏青黑胶沟槽 + 两道扇形反光 + 中间圆形照片（软边）+ 上方斜排立体名字（白到浅蓝渐变、深蓝描边和厚度）
    + 下半圈青海波浪纹 + 散落雪点。"""
    D = int(D); R = D / 2
    rgb, alpha, _ = props.vinyl_disc(D, sheen_angle=-30, seed=seed)
    base = rgb.astype(np.float32)
    base = base * np.float32([0.75, 0.95, 1.55]) + np.float32(NAVY)            # 黑胶染成藏青
    yy, xx = np.mgrid[:D, :D].astype(np.float32); r = np.hypot(xx - R, yy - R) / R
    img = Image.fromarray(np.dstack([base.clip(0, 255), np.where(r < 0.985, 255, alpha * 255)]).astype(np.uint8), 'RGBA')
    # 中间照片：直径 0.52D，边缘 0.06D 羽化进藏青
    if photo is not None:
        pr = 0.26 * D
        ph = photo.convert('RGB'); s_ = min(ph.size); ph = ph.crop(((ph.width - s_) // 2, (ph.height - s_) // 2, (ph.width + s_) // 2, (ph.height + s_) // 2))
        ph = ph.resize((int(2 * pr), int(2 * pr)), Image.LANCZOS)
        pa = np.array(ph).astype(np.float32) * np.float32([0.92, 0.96, 1.05])
        py, px = np.mgrid[:ph.height, :ph.width].astype(np.float32); prr = np.hypot(px - pr, py - pr) / pr
        m = np.clip((1 - prr) / 0.22, 0, 1)
        lay = Image.fromarray(np.dstack([pa.clip(0, 255), m * 255]).astype(np.uint8), 'RGBA')
        img.alpha_composite(lay, (int(R - pr), int(R - pr)))
    d = ImageDraw.Draw(img)
    # 下半圈青海波：一排排同心半圆，白/浅蓝/中蓝交替，上沿起伏
    wave = Image.new('RGBA', (D, D), (0, 0, 0, 0)); dw = ImageDraw.Draw(wave)
    rw = 0.075 * D
    rng = random.Random(seed)
    for row, y in enumerate(np.arange(0.70 * D, 1.05 * D, rw * 0.5)):
        off = (row % 2) * rw
        for x in np.arange(-rw + off, D + rw, 2 * rw):
            yo = y + 0.02 * D * math.sin(x / D * 6.0)
            for i, (rr_, col) in enumerate(((1.0, (235, 245, 252)), (0.78, (52, 130, 205)), (0.56, (235, 245, 252)), (0.34, (40, 108, 190)))):
                dw.ellipse([x - rw * rr_, yo - rw * rr_, x + rw * rr_, yo + rw * rr_], fill=col + (255,))
    wa = np.array(wave); wa[..., 3] = (wa[..., 3] * np.clip((r - 0.30) / 0.05, 0, 1) * (r < 0.985)).astype(np.uint8)
    # 浪的上沿只在左右两侧高、中间压低，露出照片下半部分
    top_edge = 0.66 * D + 0.14 * D * np.cos((xx[0] - R) / R * math.pi / 2) ** 2
    wa[..., 3] = (wa[..., 3] * (yy > top_edge[None, :])).astype(np.uint8)
    img.alpha_composite(Image.fromarray(wa, 'RGBA'))
    # 雪点
    for _ in range(26):
        a = rng.uniform(0, 2 * math.pi); rr_ = rng.uniform(0.32, 0.93) * R
        x, y = R + rr_ * math.cos(a), R + rr_ * math.sin(a) * 0.9
        if y > 0.72 * D: continue
        s_ = rng.uniform(0.006, 0.013) * D
        for t in range(3):
            aa = t * math.pi / 3
            d.line([(x - s_ * math.cos(aa), y - s_ * math.sin(aa)), (x + s_ * math.cos(aa), y + s_ * math.sin(aa))], fill=(235, 245, 255, 230), width=max(1, int(0.003 * D)))
    # 名字立体字：上方斜排（原片「Karry」逆时针约 12°），深蓝厚度 + 深蓝描边 + 白到浅蓝渐变
    fs = int(0.16 * D)
    font = ImageFont.truetype(find_font('Arial Rounded Bold.ttf', 'Arial Black.ttf', *props.SANS_LATIN), fs)
    txt = name[:9]
    tw = int(font.getlength(txt)) + fs; th = int(fs * 1.6)
    lay = Image.new('RGBA', (tw, th), (0, 0, 0, 0)); dl = ImageDraw.Draw(lay)
    sw = max(2, int(0.07 * fs))
    for i in range(int(0.12 * fs), 0, -1):
        dl.text((fs // 2 + i * 0.5, fs * 0.25 + i), txt, font=font, fill=(30, 70, 150, 255), stroke_width=sw, stroke_fill=(14, 30, 70, 255))
    dl.text((fs // 2, fs * 0.25), txt, font=font, fill=(255, 255, 255, 255), stroke_width=sw, stroke_fill=(14, 30, 70, 255))
    la = np.array(lay).astype(np.float32)
    grad = np.linspace(0, 1, th)[:, None, None]
    face = (la[..., :3].min(axis=2, keepdims=True) > 240)
    la[..., :3] = np.where(face, np.float32([255, 255, 255]) * (1 - grad * 0.9) + np.float32([150, 210, 250]) * grad * 0.9, la[..., :3])
    lay = Image.fromarray(la.clip(0, 255).astype(np.uint8), 'RGBA').rotate(12, resample=Image.BICUBIC, expand=True)
    sc_ = min(1.0, 0.72 * D / lay.width)
    if sc_ < 1: lay = lay.resize((int(lay.width * sc_), int(lay.height * sc_)), Image.LANCZOS)
    img.alpha_composite(lay, (int(R - lay.width / 2), int(0.24 * D - lay.height / 2)))
    # 圆外裁掉
    a = np.array(img); a[..., 3] = (a[..., 3] * np.clip((0.99 - r) * R, 0, 1)).astype(np.uint8)
    return Image.fromarray(a, 'RGBA')


class PlateSpread(Track):
    """D6：圆形平面换图。spec 可写 name（立体字，默认计划里的名字）。"""

    def __init__(self, spec, env):
        super().__init__(spec, env)
        self.st = None

    def slot_ready(self, ctx, rel):
        if rel != 0: return
        w, h = self.w, self.h
        k0, k1 = _span(self, ctx)
        km = [k0, (k0 + k1) // 2, k1 - 1]
        det = _detect([ctx.frames[k] for k in km], PLATE_VOCAB, conf=0.1)
        if det is None:
            print('包装 D6 圆形平面：没装识别环境，不画', flush=True); return
        # 杯垫这类扁平小物检测分数普遍低（0.1-0.3），门槛放低，靠后面 SAM 抠出来是不是一个完整椭圆来把关
        # 三个采样帧的检测合在一起（杯垫这类东西某一帧常漏检），同一个东西取分数最高的那次
        cands = []
        for objs in det:
            for o in objs:
                if not (o['label'] in PLATE_LABELS and o['conf'] >= 0.08 and _inside(o['box'], -0.001) and o['box'][2] - o['box'][0] >= 0.12
                        and o['box'][2] - o['box'][0] < 0.9): continue           # 贴着画面边也先留着，后面按拟合出的椭圆出画多少再判
                same = [c for c in cands if _box_iou_in(o['box'], c['box']) > 0.6 and _box_iou_in(c['box'], o['box']) > 0.6]
                if not same: cands.append(o)
                elif o['conf'] > same[0]['conf']: cands[cands.index(same[0])] = o
        cands.sort(key=lambda o: (PLATE_LABELS.index(o['label']) > 2, -o['conf'] * math.sqrt(layers._area(o['box']))))
        pick, rej = None, []
        for o in cands:
            b = o['box']; bx = [b[0] * w, b[1] * h, b[2] * w, b[3] * h]
            segs = _segs(ctx, k0, k1, bx)
            if segs is None: continue
            m0 = _main_blob(segs[k0], 0.02 * w)
            cs, _ = cv2.findContours(m0, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cs: continue
            cnt = max(cs, key=cv2.contourArea).reshape(-1, 2)
            cnt = cnt[(cnt[:, 0] > 1) & (cnt[:, 1] > 1) & (cnt[:, 0] < w - 2) & (cnt[:, 1] < h - 2)]     # 画面边切出来的直边不算轮廓
            if len(cnt) < 20: continue
            ell, inl = _ransac_ellipse(cnt, m0)
            if ell is None: continue
            (ex, ey), (ea, eb), eang = ell
            em = np.zeros_like(m0); cv2.ellipse(em, ((ex, ey), (ea, eb), eang), 1, -1)
            fill = (m0 & em).sum() / max(1, em.sum()); over = ((m0 > 0) & (em == 0)).sum() / max(1, m0.sum())
            # 是一个（可能被杯子、手挡住一块的）圆盘：轮廓一半以上落在同一个椭圆上，抠图不出椭圆，椭圆至少六成露在外面
            rej.append(f"{o['label']} 轮廓贴椭圆 {inl:.0%}、露出 {fill:.0%}、出界 {over:.0%}")
            if inl >= 0.5 and fill >= 0.6 and over <= 0.08 and _inside([(ex - ea / 2) / w, (ey - eb / 2) / h, (ex + ea / 2) / w, (ey + eb / 2) / h], -0.02):
                # 图案从圆心长出来：圆心被杯子压住的盘子，前几帧什么都看不见，排在圆心露着的后面
                cvis = m0[int(min(max(ey, 0), h - 1)), int(min(max(ex, 0), w - 1))] > 0
                sc = fill * (1.0 if cvis else 0.4) * o['conf'] ** 0.3
                if pick is None or sc > pick[3]: pick = (o, ell, fill, sc)
        if pick is not None: pick = pick[:3]
        if pick is None:
            why = '画面里没认出杯垫/盘子/唱片/圆桌' if not cands else '认出的东西抠出来都不是完整的圆（' + '；'.join(rej) + '）'
            print(f'包装 D6 圆形平面：{why}，不画', flush=True); return
        o, ell, fill = pick
        (ex, ey), (ea, eb), eang = ell
        # 让图案的「上」对着画面上方（盘子远端）：取更接近水平的那条轴当图案横轴
        eang = (eang + 90) % 180 - 90
        if abs(eang) > 45: eang = eang - 90 if eang > 0 else eang + 90; ea, eb = eb, ea
        # 圆 → 椭圆的仿射（正交近似透视），图案坐标 [0, P]²
        P = 900
        th_ = math.radians(eang); Rm = np.array([[math.cos(th_), -math.sin(th_)], [math.sin(th_), math.cos(th_)]])
        A = Rm @ np.diag([ea / P, eb / P])
        A0 = np.vstack([np.hstack([A, (np.array([ex, ey]) - A @ np.array([P / 2, P / 2]))[:, None]]), [0, 0, 1]])
        e = 0.35 * max(ea, eb)
        q = cv2.boxPoints(((ex, ey), (ea + 2 * e, eb + 2 * e), eang))
        quads = layers.plane_track(ctx.frames, q, k0)
        mats = _quad_mats(quads, k0, k1)
        # 挡在圆盘前面的东西：和圆盘框相交、底边落在圆盘中线以下（放在上面的杯子、伸进来的手），三个采样帧里哪一帧先出现就从哪一帧开始抠
        occ = np.zeros((k1 - k0, h, w), np.float32); names = []
        pb = [(ex - ea / 2) / w - 0.02, (ey - eb / 2) / h - 0.02, (ex + ea / 2) / w + 0.02, (ey + eb / 2) / h + 0.02]   # 椭圆外框（含被挡住的部分）
        for kk, objs in zip(km, det):
            for o2 in objs:
                if o2['label'] not in OCCLUDERS or o2['conf'] < 0.25: continue
                b2 = o2['box']
                if max(_box_iou_in(b2, pb), _box_iou_in(pb, b2)) < 0.04 or b2[3] < (pb[1] + pb[3]) / 2: continue
                if any(_box_iou_in(b2, x) > 0.6 for x, _ in names): continue
                sg = _segs(ctx, kk, k1, [b2[0] * w, b2[1] * h, b2[2] * w, b2[3] * h])
                if sg is None: continue
                names.append((b2, o2['label']))
                for k, m in sg.items(): occ[k - k0] = np.maximum(occ[k - k0], m.astype(np.float32))
        occ = np.stack([cv2.GaussianBlur(cv2.dilate(m, np.ones((3, 3), np.uint8)), (0, 0), 1.0 * self.S) for m in occ])
        name = self.spec.get('name') or (self.env.get('plan') or {}).get('name') or 'ODD'
        cover = self.env.get('cover')
        photo = Image.fromarray(np.asarray(cover)) if cover is not None else None
        pat = picture_disc(P, photo, name)
        pa = np.array(pat).astype(np.float32); pa[..., :3] *= pa[..., 3:4] / 255
        self.st = dict(mats=mats, A0=A0, P=P, pat=pa, occ=occ, k0=k0, k1=k1, ell=ell)
        print(f"包装 D6 圆形平面：{o['label']}（{o['conf']:.2f}）拟合成椭圆 宽 {ea / w:.0%}、高 {eb / w:.0%} 画宽、{fill:.0%} 露在外面 → 画胶唱片图案从中心扩散铺满，"
              f"落拍缩到 88% 再回弹" + (f"；{'、'.join(l for _, l in names)}挡在图案前面" if names else ''), flush=True)

    def draw(self, ctx, rel, k, t, top, behind):
        st = self.st
        if rel != 0 or st is None or not (st['k0'] <= k < st['k1']): return
        w, h = self.w, self.h
        f = (t - self.t0) * FPS
        s = interp_track(SPREAD, f)
        P = st['P']; S_ = np.array([[s, 0, P / 2 * (1 - s)], [0, s, P / 2 * (1 - s)], [0, 0, 1]])
        Hk = st['mats'][k] @ st['A0'] @ S_
        out = cv2.warpPerspective(st['pat'], Hk, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        a = out[..., 3:4] / 255
        if not (a > 0.01).any(): return
        # 光影：按底下平面这一帧的明暗（相对整块平面的平均亮度）调图案，杯子投下的影子、桌面反光都落在图案上
        fr = ctx.frames[k].astype(np.float32)
        lum = cv2.GaussianBlur(fr.mean(axis=2), (0, 0), 3 * self.S)
        m = a[..., 0] > 0.5
        ratio = np.clip(lum / max(1.0, float(np.median(lum[m]))), 0.55, 1.25) ** 0.7 if m.any() else 1.0
        rgb = out[..., :3] * (ratio[..., None] if m.any() else 1.0)
        oc = st['occ'][k - st['k0']][..., None]
        a = a * (1 - oc); rgb = rgb * (1 - oc)
        ctx.frames[k][:] = (fr * (1 - a) + rgb).clip(0, 255).astype(np.uint8)


# ======================================================================
# D12 酒：左上角竖排「未成年人禁止飲酒」（富士山下 f162-f214、f343-f403）
# 白色宋体（繁体「飲」照原片），单字高 2.1% 画高、字距 2.26% 画高，整列中心距左边 5.3% 画宽、从 3.8% 画高处开始；85% 不透明，无描边无阴影。
# 只在认出酒瓶/酒杯的镜头位出现：先开放词表找瓶子杯子，再用 CLIP 判断是不是酒（咖啡、奶茶、矿泉水瓶不算）；
# 进场 7 帧淡入；下一个镜头位没有酒就在切点前 2 帧淡出完（8 帧），有酒就一直挂着。
# ======================================================================

DRINK_VOCAB = ['bottle', 'wine bottle', 'beer bottle', 'cup', 'glass', 'wine glass', 'mug', 'beer can', 'can', 'person', 'hand']
ALC_PROMPTS = ['a bottle of wine', 'a bottle of beer', 'a bottle of liquor', 'a bottle of plum wine', 'a bottle of sake', 'a glass of red wine',
               'a glass of beer', 'a cocktail', 'a can of beer', 'a glass of whisky', 'a champagne glass', 'a glass of liqueur with ice']
NON_PROMPTS = ['a cup of coffee', 'an iced latte in a glass', 'a plastic water bottle', 'a bottle of water', 'a cup of tea', 'a matcha latte',
               'a cup of milk tea', 'a bottle of soda', 'a ceramic mug', 'a glass of juice', 'a glass of water', 'a coffee mug']
ALC_P = 0.82                       # CLIP 判成酒的概率门槛（实测：原片梅見瓶/杯 0.91-1.0，用户素材咖啡/抹茶/矿泉水瓶 ≤ 0.48）
WARN_TEXT = '未成年人禁止飲酒'
WARN_X, WARN_Y, WARN_CH, WARN_PITCH, WARN_A = 0.053, 0.038, 0.0208, 0.0226, 0.85
WARN_IN, WARN_OUT, WARN_GAP = 7, 8, 2

_CLIP_CODE = r'''
import sys, json, torch, clip
from PIL import Image
job = json.load(open(sys.argv[1]))
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
m, pre = clip.load(job['weights'], device=dev)
P = job['alc'] + job['non']
with torch.no_grad():
    tf = m.encode_text(clip.tokenize(P).to(dev)); tf /= tf.norm(dim=-1, keepdim=True)
    out = []
    for p in job['crops']:
        f = m.encode_image(pre(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)); f /= f.norm(dim=-1, keepdim=True)
        pr = (100 * f @ tf.T).softmax(-1)[0].cpu().tolist()
        out.append([sum(pr[:len(job['alc'])]), P[max(range(len(P)), key=lambda i: pr[i])]])
json.dump(out, open(job['out'], 'w'))
'''


def _is_alcohol(frames):
    """几帧画面里的瓶子杯子各判一次是不是酒，返回 [(帧序号, 物体名, 酒的概率, 最像的描述)]；识别环境或 CLIP 权重缺失返回 None。"""
    wts = os.path.join(perceive.MODELS, 'weights', 'clip', 'ViT-B-32.pt')
    if not perceive.available() or not os.path.exists(wts): return None
    det = _detect(frames, DRINK_VOCAB, conf=0.12)
    if det is None: return None
    d = os.path.join(CACHE, 'alc_' + _fkey(frames, ALC_P)); os.makedirs(d, exist_ok=True)
    crops, meta = [], []
    for i, (fr, objs) in enumerate(zip(frames, det)):
        H_, W_ = fr.shape[:2]
        for j, o in enumerate(o for o in objs if o['label'] not in ('person', 'hand') and o['conf'] >= 0.2):
            b = o['box']; bw, bh = b[2] - b[0], b[3] - b[1]
            if bw * bh < 0.002: continue
            x0, y0 = int(max(0, (b[0] - 0.15 * bw) * W_)), int(max(0, (b[1] - 0.15 * bh) * H_))
            x1, y1 = int(min(W_, (b[2] + 0.15 * bw) * W_)), int(min(H_, (b[3] + 0.15 * bh) * H_))
            p = os.path.join(d, f'{i}_{j}.jpg'); cv2.imwrite(p, cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_RGB2BGR))
            crops.append(p); meta.append((i, o['label']))
    if not crops: return []
    out = os.path.join(d, 'clip.json')
    if not os.path.exists(out):
        jp = os.path.join(d, 'job.json'); sp = os.path.join(d, 'clip_job.py')
        json.dump(dict(weights=wts, alc=ALC_PROMPTS, non=NON_PROMPTS, crops=crops, out=out), open(jp, 'w'))
        open(sp, 'w').write(_CLIP_CODE)
        r = subprocess.run([perceive.VENV_PY, sp, jp], capture_output=True, text=True)
        if r.returncode or not os.path.exists(out): return None
    res = json.load(open(out))
    return [(i, lab, p, desc) for (i, lab), (p, desc) in zip(meta, res)]


class AlcoholWarning(Track):
    """D12：有酒的镜头位左上角竖排合规字。spec 可写 text 换字。"""

    def __init__(self, spec, env):
        super().__init__(spec, env)
        self.has, self.slot_t = {}, {}
        self.img = None

    def _text_img(self):
        if self.img is None:
            h = self.h; k = 3
            ch = WARN_CH * h; pitch = WARN_PITCH * h
            fp = find_font('Songti.ttc', *props.SERIF_CN)
            try: font = ImageFont.truetype(fp, int(ch * 1.08 * k), index=7)      # Songti TC Regular（繁体字形）
            except Exception: font = ImageFont.truetype(fp, int(ch * 1.08 * k))
            txt = self.spec.get('text') or WARN_TEXT
            W_ = int(ch * 1.6 * k); H_ = int((pitch * len(txt) + ch) * k)
            im = Image.new('RGBA', (W_, H_), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
            for i, c in enumerate(txt):
                d.text((W_ / 2, (i * pitch + ch / 2) * k), c, font=font, fill=(255, 255, 255, 255), anchor='mm')
            self.img = im.resize((W_ // k, H_ // k), Image.LANCZOS)
        return self.img

    def slot_ready(self, ctx, rel):
        k0, k1 = _span(self, ctx) if rel == 0 else (0, min(ctx.n, max(1, int(round((self.t1 - ctx.s['t0']) * FPS)))))
        self.slot_t[rel] = (ctx.s['t0'], ctx.s['t1'])
        ks = sorted({k0, (k0 + k1) // 2, max(k0, k1 - 1)})
        res = _is_alcohol([ctx.frames[k] for k in ks])
        if res is None:
            self.has[rel] = False
            print(f'包装 D12 未成年人禁止饮酒：没装识别环境（或缺 CLIP 权重），第 {rel + 1} 段不挂', flush=True); return
        hit = {i for i, _, p, _ in res if p >= ALC_P}
        self.has[rel] = len(hit) >= min(2, len(ks))
        best = max(res, key=lambda r: r[2]) if res else None
        if self.has[rel]:
            print(f"包装 D12 未成年人禁止饮酒：镜头位 {ctx.s['i']} 认出酒（{best[1]}，像「{best[3]}」，{best[2]:.0%}，{len(hit)}/{len(ks)} 帧）→ 左上竖排合规字", flush=True)
        else:
            what = f"最像酒的是{best[1]}「{best[3]}」{best[2]:.0%}" if best else '没有瓶子杯子'
            print(f"包装 D12 未成年人禁止饮酒：镜头位 {ctx.s['i']} 没认出酒（{what}），不挂", flush=True)

    def draw(self, ctx, rel, k, t, top, behind):
        if not self.has.get(rel): return
        s0, s1 = self.slot_t[rel]
        start = self.t0 if rel == 0 else (s0 if self.has.get(rel - 1) else s0 + 5 / FPS)
        a_in = 1.0 if rel > 0 and self.has.get(rel - 1) else min(1.0, max(0.0, (t - start) * FPS / WARN_IN))
        if self.t1 < s1 - 0.5 / FPS: end = self.t1                         # 轨道在镜头中间结束
        elif self.has.get(rel + 1) and self.t1 > s1 + 0.5 / FPS: end = None   # 下一个镜头位也有酒：不淡出
        else: end = s1 - WARN_GAP / FPS
        a_out = 1.0 if end is None else min(1.0, max(0.0, (end - t) * FPS / WARN_OUT))
        a = WARN_A * a_in * a_out
        if a <= 0.01: return
        im = self._text_img()
        paste(top, im, (WARN_X * self.w, WARN_Y * self.h - WARN_CH * self.h * 0.0), alpha=a, anchor=(0.5, 0.0))


REGISTRY = {'D4': LampBloom, 'D5': SignEmoji, 'D6': PlateSpread, 'D12': AlcoholWarning}
NAMES = {'D4': '灯亮藤蔓开花', 'D5': 'emoji 盖路牌', 'D6': '圆盘换图', 'D12': '未成年人禁止饮酒'}

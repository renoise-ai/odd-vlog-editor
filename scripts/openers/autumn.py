"""一年秋（a3_autumn）的开场轨道：A5 橘子砸中主体。"""
import hashlib, json, math, os, subprocess
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from common import FPS, find_font
import props
import effects as fx
import layers
import perceive
from layers import CACHE_DIR as CACHE, frames_key as _fkey, detect_frames as _detect, segment_frames as _segment, box_in as _box_iou_in
from props import soft_rgba as _soft
from .base import Track, ease_out, ease_in_out, interp_track, paste, _mat_pt, _mat_scale, _box_center, song_parts


# ======================================================================
# A5 一年秋：🍊 贴地 → 弹飞 → 下一镜从天而降砸中主体（受击红闪 + 3 个生气符号）→ 反弹出画
# 帧号 fN 指原片第 N 帧（30fps），实测见 逐帧记录/audit_orange-loop.md 和 a3_autumn.md 第 3 节
# ======================================================================

ORANGE_H = 0.172                  # 整个 emoji（含叶子）高 / 画宽，f0-f53 全程不变；按橘身宽 15.5% 画宽（167px/1080）反推
ORANGE_SX = 1.08                  # 原片橘身宽高比 1.10，Apple 位图 1.02，横向拉宽
ORANGE_GAMMA = (1.7, 1.35, 1.0)   # 逐通道 gamma：原片橘身均值 (198,101,43)、暗部 (148,48,12)，Apple 原图 (219,123,44)、(179,77,8)
G = 0.0125                        # 重力，画宽/帧²（f30-f36 每帧下落 48→84→…→140px）
SPIN = (-13, -7)                  # 第二镜逆时针自转：f43 前每帧 -13°，之后 -7°（f43 叶子朝正下 -180°）
# 三个生气符号：相对砸中时橘子中心的偏移（画宽、画高比例）、最大直径（画宽比例）、砸中后第几帧冒出、基础角度（f40-f55）
ANGER = ((-0.006, -0.057, 0.067, 4, 0), (0.006, 0.008, 0.103, 6, 8), (0.109, -0.065, 0.070, 9, -6))


def orange_img(ch, size):
    """🍊 贴图：Apple emoji 按长边 size 出图，横向拉 8%，逐通道 gamma 压深偏红，alpha 腐蚀 1px 去掉位图自带的浅粉亮边，再轻微柔化；无描边无投影。"""
    im = props.emoji(ch, size)
    im = im.resize((max(1, round(im.width * ORANGE_SX)), im.height), Image.LANCZOS)
    a = np.array(im).astype(np.float32)
    for c, g in enumerate(ORANGE_GAMMA):
        a[..., c] = 255 * (a[..., c] / 255) ** g
    out = Image.fromarray(a.clip(0, 255).astype(np.uint8), 'RGBA')
    out.putalpha(out.split()[3].filter(ImageFilter.MinFilter(3)))
    return _soft(out, size / 300)     # 原片贴图是放大过的，果皮细纹看不到


def anger_mark(d_px, angle=0.0):
    """生气符号（f40-f55 放大对照）：三条 U 形粗黑臂按 120° 排开，U 底朝中心、两端外翘，三条臂的白边在中心连成一片；
    每条臂是一条二次贝塞尔：弯折点离中心 0.13 直径，两端在 0.39 直径处、偏离臂轴 ±40°（腿接近直线、弯折处圆）；
    黑臂粗 14.5% 直径，白边 3.5%。angle 顺时针为正。"""
    def fn(d, im, k):
        S = im.size[0]; c = np.array([S / 2, S / 2])
        b, R, psi = 0.13, 0.39, math.radians(40)
        arms = []
        for i in range(3):
            a = math.radians(angle - 90 + i * 120)
            u = np.array([math.cos(a), math.sin(a)]); v = np.array([-u[1], u[0]])
            p0 = c + S * R * (math.cos(psi) * u + math.sin(psi) * v)
            p2 = c + S * R * (math.cos(psi) * u - math.sin(psi) * v)
            p1 = 2 * (c + S * b * u) - (p0 + p2) / 2          # 让曲线中点正好落在弯折点
            arms.append([(1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t * t * p2 for t in np.linspace(0, 1, 80)])
        for col, wd in (((255, 255, 255, 255), S * 0.215), ((12, 12, 12, 255), S * 0.145)):
            for pts in arms:                                  # 圆头笔刷沿曲线盖章，没有接缝
                for x, y in pts:
                    d.ellipse([x - wd / 2, y - wd / 2, x + wd / 2, y + wd / 2], fill=col)
    return props._ss(fn, d_px, d_px, 3)


def _smear(img, ang, dang, vx, vy, L, n=9):
    """运动模糊：贴图沿速度方向平移 L 像素、同时转过 dang 度，叠 n 层取平均（预乘 alpha），返回中心不变的 RGBA。"""
    sp = math.hypot(vx, vy) or 1.0
    ux, uy = vx / sp, vy / sp
    R = int(math.hypot(img.width, img.height) / 2 + L / 2 + 4)
    acc = np.zeros((2 * R, 2 * R, 4), np.float32)
    for i in range(n):
        s = i / (n - 1) - 0.5
        r = img.rotate(-(ang + dang * s), resample=Image.BICUBIC, expand=True)
        a = np.array(r).astype(np.float32)
        a[..., :3] *= a[..., 3:4] / 255
        x0 = int(round(R + ux * L * s - r.width / 2)); y0 = int(round(R + uy * L * s - r.height / 2))
        acc[y0:y0 + r.height, x0:x0 + r.width] += a
    acc /= n
    rgb = acc[..., :3] / np.maximum(acc[..., 3:4], 1e-3) * 255
    return Image.fromarray(np.dstack([rgb, acc[..., 3]]).clip(0, 255).astype(np.uint8), 'RGBA')


def _ground_anchor(frame):
    """第一镜贴地点：原片橘子放在地面白漆字「ㅇ」的圈里。先在画面 25%-85% 高度找亮白的圆环（环比圈内亮），
    找不到就放在画面下 1/3（地面）。返回像素坐标。"""
    h, w = frame.shape[:2]
    g = cv2.medianBlur(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), 5)
    cs = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.5, minDist=0.1 * w, param1=120, param2=55,
                          minRadius=int(0.05 * w), maxRadius=int(0.12 * w))
    best = None
    if cs is not None:
        for x, y, r in cs[0][:20]:
            if not 0.25 * h <= y <= 0.85 * h: continue
            ring = np.zeros_like(g); cv2.circle(ring, (int(x), int(y)), int(r), 255, max(2, int(0.15 * r)))
            disc = np.zeros_like(g); cv2.circle(disc, (int(x), int(y)), int(0.6 * r), 255, -1)
            rv, dv = g[ring > 0].mean(), g[disc > 0].mean()
            if rv > 150 and rv - dv > 40 and (best is None or rv - dv > best[0]):
                best = (rv - dv, float(x), float(y))
    return (best[1], best[2]) if best else (0.5 * w, 0.67 * h)


# ---------- 起飞动机：原片是脚踢飞地上的橘子，素材里没有踢的动作时，要给橘子一个看得懂的起飞理由 ----------
MOVERS = ['person', 'dog', 'cat', 'car', 'bus', 'bicycle', 'motorcycle']
GROUND = ['road', 'sidewalk', 'street', 'crosswalk', 'ground', 'floor', 'grass', 'pavement']
LIVE = ('person', 'dog', 'cat')


def _tracks(frames, w, h):
    """每隔一帧检测会动的东西（人、动物、车），按位置串成轨迹；返回 (轨迹列表, 地面框列表)。没装识别环境返回 None。"""
    n = len(frames); ks = list(range(0, n, 2))
    if ks[-1] != n - 1: ks.append(n - 1)
    det = _detect([frames[k] for k in ks], MOVERS + GROUND, conf=0.1)
    if det is None: return None
    tracks, ground = [], []
    for k, objs in zip(ks, det):
        for o in objs:
            b = np.array(o['box']) * [w, h, w, h]
            if o['label'] in GROUND and o['conf'] >= 0.1: ground.append(b); continue
            if o['label'] not in MOVERS or o['conf'] < 0.25: continue
            best, bd = None, None
            for tr in tracks:
                if tr['k'][-1] >= k or k - tr['k'][-1] > 6 or (tr['label'] in LIVE) != (o['label'] in LIVE): continue
                pb = tr['b'][-1]
                dc = math.hypot((b[0] + b[2] - pb[0] - pb[2]) / 2, (b[1] + b[3] - pb[1] - pb[3]) / 2)
                if dc < 0.5 * max(pb[2] - pb[0], pb[3] - pb[1]) + 0.03 * w and (bd is None or dc < bd): best, bd = tr, dc
            if best is None: tracks.append(dict(label=o['label'], k=[k], b=[b]))
            else: best['k'].append(k); best['b'].append(b)
    for tr in tracks:
        kk = np.array(tr['k'], float); cx = np.array([(b[0] + b[2]) / 2 for b in tr['b']])
        tr['vx'] = float(np.polyfit(kk, cx, 1)[0]) if len(kk) >= 3 else 0.0
    return tracks, ground


def _box_at(tr, k):
    if not tr['k'][0] <= k <= tr['k'][-1]: return None
    return np.array([np.interp(k, tr['k'], [b[i] for b in tr['b']]) for i in range(4)])


def _kick_peak(frames, b, L, w):
    """主体框下 1/4（脚、爪）在起飞拍点前后 4 帧里的光流峰值：扣掉整体平移后的局部速度。返回 (峰值帧, 接触点, 横向方向) 或 None。"""
    x0, y0, x1, y1 = [int(v) for v in b]; y0 = int(y1 - 0.25 * (y1 - y0))
    best = None
    mags = []
    for k in range(max(1, L - 4), min(len(frames), L + 4)):
        g0 = cv2.cvtColor(frames[k - 1], cv2.COLOR_RGB2GRAY)[::2, ::2]; g1 = cv2.cvtColor(frames[k], cv2.COLOR_RGB2GRAY)[::2, ::2]
        fl = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        reg = fl[max(0, y0 // 2):max(1, y1 // 2), max(0, x0 // 2):max(1, x1 // 2)]
        if reg.size == 0: continue
        res = reg - np.median(fl.reshape(-1, 2), axis=0)          # 扣掉运镜
        mag = np.linalg.norm(res, axis=2) * 2
        mags.append(mag.mean())
        if best is None or mag.max() > best[0]:
            yy, xx = np.unravel_index(np.argmax(cv2.GaussianBlur(mag, (0, 0), 3)), mag.shape)
            best = (float(mag.max()), k, (x0 + 2 * xx, y0 + 2 * yy), float(np.sign(res[..., 0].mean()) or 1.0))
    if best is None or not mags: return None
    if best[0] < 0.012 * w or best[0] < 2.5 * np.median(mags): return None
    return best[1], best[2], best[3]


def _launch_motive(frames, L, size, body, w, h):
    """选起飞动机，按优先级：
    1 接触：大个子的人/动物，脚下在拍点前后有一下明显的局部动作（踢、迈腿、扑）→ 橘子放在那只脚前，在动作峰值那帧弹飞，方向顺着动作；
    2 带飞：有人或车从旁边经过 → 橘子放在它拍点那一帧的脚前（车头前），走到跟前的那一帧被带飞，方向顺着它走的方向；
    3 自己蹦：都没有 → 橘子放在画面里真实的地面上，拍点前压扁蓄力 3 帧、起跳拉长（squash & stretch），看起来是故意蹦走的。
    返回 dict(kind, desc, at, L, dirx)。"""
    tk = _tracks(frames, w, h)
    tracks, ground = tk if tk else ([], [])
    def rest_y(foot):                                   # 橘子底边贴着脚踩的地面
        return float(min(foot, h - 0.01 * h) - 0.42 * size)
    # 1 接触
    for tr in sorted([t for t in tracks if t['label'] in LIVE], key=lambda t: -(_box_at(t, L)[3] - _box_at(t, L)[1]) if _box_at(t, L) is not None else 0):
        b = _box_at(tr, L)
        if b is None or b[3] - b[1] < 0.3 * h or b[3] < 0.5 * h: continue
        pk = _kick_peak(frames, b, L, w)
        if pk:
            kp, (fx, fy), dirx = pk
            return dict(kind='contact', desc=f'接触：{tr["label"]} 脚下第 {kp} 帧有一下动作，橘子贴在那只脚前被踢飞',
                        at=(float(np.clip(fx + dirx * 0.5 * body, 0.5 * body, w - 0.5 * body)), rest_y(b[3])), L=kp, dirx=dirx)
    # 2 带飞：在动、脚踩在画面下半（地面上）；拍点那帧经过点出画了，就在拍点前后几帧里找最近的一帧（宁可离拍点近）
    best = None
    for tr in tracks:
        if abs(tr['vx']) < 0.002 * w: continue
        dirx = float(np.sign(tr['vx']))
        for dk in (0, -1, 1, -2, 2, -3, -4):
            b = _box_at(tr, L + dk)
            # 远处的小人旁边放一个比他还大的橘子不成立：经过的人/车至少要比橘子高 20%
            if b is None or b[3] < 0.45 * h or b[3] - b[1] < 1.2 * size: continue
            x = (b[0] + b[2]) / 2 + dirx * (0.22 * (b[2] - b[0]) + 0.5 * body)
            if 0.6 * body <= x <= w - 0.6 * body:
                score = (b[3] - b[1]) / h - 0.04 * abs(dk)
                if best is None or score > best[0]: best = (score, tr, b, L + dk, x, dirx)
                break
    if best:
        _, tr, b, kL, x, dirx = best
        return dict(kind='pass', desc=f'带飞：{tr["label"]}（{"向右" if dirx > 0 else "向左"}走）第 {kL} 帧经过时把橘子带飞',
                    at=(float(x), min(rest_y(b[3]), h - 0.5 * size)), L=kL, dirx=dirx)
    # 3 自己蹦：地面框里挑最大、最靠下的，放在它下半部分；没认出地面就用白漆圈或画面下方
    gs = [g for g in ground if g[3] >= 0.6 * h and (g[2] - g[0]) > 0.2 * w]
    if gs:
        g = max(gs, key=lambda g: (g[2] - g[0]) * (g[3] - g[1]))
        x = float(np.clip((g[0] + g[2]) / 2, 0.3 * w, 0.7 * w)); y = float(np.clip(g[1] + 0.6 * (g[3] - g[1]), 0.55 * h, 0.85 * h))
        where = '认出的地面'
    else:
        x, y = _ground_anchor(frames[0])
        where = '地面白漆圈' if (x, y) != (0.5 * w, 0.67 * h) else '画面下方'
        if (x, y) == (0.5 * w, 0.67 * h) or y < 0.5 * h: x, y = 0.5 * w, 0.8 * h; where = '画面下方'
    for tr in tracks:                                   # 别放在人、车身上
        for k in range(0, L + 1, 2):
            b = _box_at(tr, k)
            if b is not None and b[0] - 0.5 * body < x < b[2] + 0.5 * body and b[1] < y < b[3]:
                x = b[0] - 0.6 * body if x - b[0] > b[2] - x and b[0] > body else b[2] + 0.6 * body
    return dict(kind='self', desc=f'自己蹦：放在{where}，压扁蓄力后起跳', at=(float(np.clip(x, body, w - body)), y), L=L, dirx=-1.0)


class OrangeHit(Track):
    NEEDS = {1: {'subject': {'labels': ['cat', 'dog', 'person', 'cow', 'bird']}}}

    def __init__(self, spec, env):
        super().__init__(spec, env)
        self.size = ORANGE_H * self.w
        self.img = orange_img(spec.get('emoji', '🍊'), self.size)
        al = np.array(self.img.split()[3]) > 128               # 橘身宽：下 60% 高度里的不透明宽度（不含叶子）
        cols = np.nonzero(al[int(al.shape[0] * 0.4):].any(axis=0))[0]
        self.body = float(cols.max() - cols.min() + 1) if len(cols) else 0.155 * self.w
        # 计划里 hook.at 带 needs_anchor 时只是占位默认值，按画面自己找
        self.at = None if spec.get('needs_anchor') else spec.get('at')
        self.state = {}
        self.Sx = self.w / 972                       # 原片速度按 972 宽的卡片量的

    def slot_ready(self, ctx, rel):
        st = self.state; S = self.Sx
        if rel == 0:
            n = ctx.n
            L = min(int(self.spec.get('launch', 0.567) * FPS), max(1, n - 8))       # f17 最后一帧贴地，f18 起飞（拍点 0.557 后 1 帧）
            if self.at:
                mv = dict(kind='fixed', desc='计划指定位置', at=(self.at[0] * self.w, self.at[1] * self.h), L=L, dirx=-1.0)
            else:
                mv = _launch_motive(ctx.frames, L, self.size, self.body, self.w, self.h)
            print(f"开场/包装 A5 起飞动机：{mv['desc']}", flush=True)
            L = st['launch'] = int(np.clip(mv['L'], 3, max(3, n - 6)))
            st['kind'], st['dirx'] = mv['kind'], mv['dirx']
            x0, y0 = mv['at']
            q = 0.06 * self.w
            quad = [(x0 - q, y0 - q), (x0 + q, y0 - q), (x0 + q, y0 + q), (x0 - q, y0 + q)]
            # 落点按起飞那一帧定，向后、向前各跟一次地面（跟着运镜和手持晃动）
            fwd = layers.plane_track(ctx.frames, quad, L)
            bwd = layers.plane_track(ctx.frames[::-1], quad, n - 1 - L)[::-1]
            quads = bwd[:L] + fwd[L:]
            st['ground'] = [(np.mean(qd, axis=0), math.degrees(math.atan2(qd[1][1] - qd[0][1], qd[1][0] - qd[0][0]))) for qd in quads]
            (cx, cy), _ = st['ground'][L]
            jm = min(n - 1 - L, 5) - 0.3
            # 原片 v0 = (-35,-150)/帧、重力 12/帧²，f22 中心到顶边被裁掉一半、f23 起画面里没有橘子；起点偏低时加大初速，保证同样在第 5 帧碰顶边
            st['vy'] = max(150 * S, (cy + 0.02 * self.h + 6 * S * jm * jm) / jm)
            st['exit_x'] = cx + st['dirx'] * 35 * S * jm
        elif rel == 1:
            k_hit = min(int(round(self.spec.get('hit_after', 0.34) * FPS)), ctx.n - 6)    # f36 = 入镜后第 10 帧
            m = ctx.mask('subject', k_hit)
            w, h, bw = self.w, self.h, self.body
            if m is not None and m.mean() > 0.003:
                ys, xs = np.nonzero(m > 0.5)
                top = ys.min(); band = ys < top + (ys.max() - top) * 0.25
                i = int(np.argmin(xs[band] + ys[band]))                # 头部最左上的轮廓点 = 接触点
                tx, ty = xs[band][i] - 0.5 * bw, ys[band][i] - 0.5 * bw  # 橘子贴着头边，不压头顶中心
                if not 0.30 * h <= ty <= 0.55 * h:                     # 头顶贴着画面边：改砸头侧面
                    ty = float(np.clip(ty, 0.30 * h, 0.55 * h))
                    rows = (ys >= ty) & (ys <= ty + 0.6 * bw)
                    if rows.any(): tx = xs[rows].min() - 0.5 * bw
                tx = float(np.clip(tx, 0.32 * w, 0.75 * w))             # 原片 0.40 画宽；太靠左会提前从左边弹出画
                fx.red_hit(ctx, k_hit, dict(frames=5))
                st['subject'] = True
            else:
                tx, ty = w * 0.40, h * 0.47                            # 原片砸中点 (0.40, 0.47)
                st['subject'] = False
            st['hit'] = (k_hit, float(tx), float(ty))

    def draw(self, ctx, rel, k, t, top, behind):
        st = self.state; S = self.Sx
        if rel == 0:
            L = st['launch']
            self_hop = st.get('kind') == 'self'
            if k <= L:
                (cx, cy), ang = st['ground'][k]
                e = (k - (L - 3)) / 3 if self_hop and k > L - 3 else 0.0      # 自己蹦：起飞前 3 帧压扁蓄力，底边贴地不动
                if e > 0:
                    sy, sx = 1 - 0.28 * ease_out(e, 2), 1 + 0.2 * ease_out(e, 2)
                    paste(top, self.img, (cx, cy + 0.5 * self.img.height), ang, sx=sx, sy=sy, anchor=(0.5, 1.0))
                else:
                    paste(top, self.img, (cx, cy), ang)
            else:
                # 弹飞：不旋转、不模糊；f18 第一帧只走 0.7 帧的位移（一帧起速），f19 最快；方向顺着起飞动机（原片向左上）
                (cx, cy), ang = st['ground'][L]
                j = k - L - 0.3
                x = cx + st['dirx'] * 35 * S * j; y = cy - st['vy'] * j + 0.5 * 12 * S * j * j
                u = max(0.0, 1 - (k - L - 1) / 3) if self_hop else 0.0          # 自己蹦：起跳拉长，3 帧内回弹成圆
                paste(top, self.img, (x, y), ang, sx=1 - 0.18 * u, sy=1 + 0.3 * u)
        elif rel == 1 and 'hit' in st:
            k_hit, tx, ty = st['hit']
            T = 7; ent = k_hit - T                     # f29 从顶边露头，f30-f36 匀加速掉 7 帧
            dst = behind if k in ctx.fg_extra else top  # 下一镜前景预入场的帧：橘子和符号夹在前景后面
            g = G * self.w
            pos = None
            if ent <= k <= k_hit:
                j = k - ent; ex = st.get('exit_x', tx)
                y0 = -0.36 * self.size                 # f29 只露出底部约 27px
                v0 = max(0.0, (ty - y0 - 0.5 * g * T * T) / T)
                pos = (ex + (tx - ex) * j / T, y0 + v0 * j + 0.5 * g * j * j)
                vel = ((tx - ex) / T, v0 + g * j)
                ang, spin = SPIN[0] * j, SPIN[0]
            elif k > k_hit:
                # 反弹：x 匀速 -23/帧，初速向上 37/帧，重力 11/帧²；砸中点比原片 (0.40 画宽) 靠左时按比例放慢横移，同样在 f51-f53 出左边
                j = k - k_hit
                vx = -23 * S * float(np.clip(tx / (0.40 * self.w), 0.6, 1.5))
                pos = (tx + vx * j, ty - 37 * S * j + 0.5 * 11 * S * j * j)
                vel = (vx, -37 * S + 11 * S * j)
                ang = SPIN[0] * (T + min(j, 7)) + SPIN[1] * max(0, j - 7)
                spin = SPIN[0] if j <= 7 else SPIN[1]
            if pos and -self.size < pos[0] < self.w + self.size and pos[1] < self.h + self.size:
                # 第二镜全程发软：方向模糊长 0.25×速度、6-26px（1080 宽），叠半帧自转，再整体 2px 高斯（f41 最高点几乎不动也是软的）
                Lb = float(np.clip(0.25 * math.hypot(*vel), 6 * self.S, 26 * self.S))
                im = _smear(self.img, ang, spin * 0.5, vel[0], vel[1], Lb)
                im = _soft(im, 2 * self.S)
                paste(dst, im, pos)
            if st.get('subject') and k > k_hit:
                # 三个生气符号：砸中后 4、6、9 帧依次冒出，第一帧约 45px（1080 宽），2 帧内长到最大，之后逐帧随机抖（±10% 尺寸、±12°）
                for dx, dy, dm, start, a0 in ANGER:
                    j = k - k_hit - start
                    if j < 0: continue
                    rng = np.random.default_rng(k * 7 + start)
                    dmax = dm * self.w
                    if j < 2:
                        d0 = min(0.6 * dmax, 0.045 * self.w)
                        d, a = d0 + (dmax - d0) * ease_out(j / 2), a0
                    else:
                        d, a = dmax * rng.uniform(0.9, 1.1), a0 + rng.uniform(-12, 12)
                    cx = float(np.clip(tx + dx * self.w, d / 2 + 0.01 * self.w, self.w - d / 2 - 0.01 * self.w))
                    cy = max(ty + dy * self.h, d / 2 + 0.02 * self.h)
                    paste(dst, anger_mark(max(8, int(d)), a), (cx, cy))


def _full_frames(ctx):
    """这个镜头位的完整原始画面（不裁 3:4、不加运镜）：屏幕、镜子常常比 3:4 画面大或被运镜推出去，要在完整画面里认和抠。
    返回 (帧列表, 换算)：完整画面按「3:4 裁切区域宽 = 蒙版宽 MW」缩放，换算 = (缩放, 裁切左上 x, y)（缩放后像素）。"""
    import render as _r                     # 渲染主程序里的裁切函数（用到时才导入，避免循环导入）
    from common import sdr_chain
    clip, ps = ctx.clip, ctx.ps
    cw, ch, x, y = _r.crop_box(clip, ps.get('crop', [0.5, 0.45]), ps.get('zoom', 1.0))
    s = layers.MW / cw
    FW, FH = int(round(clip['width'] * s / 2)) * 2, int(round(clip['height'] * s / 2)) * 2
    vf = f"{sdr_chain(clip['hdr'])},fps={FPS},scale={FW}:{FH}:flags=area,tpad=stop_mode=clone:stop_duration=5,format=rgb24"
    p = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f"{max(0, ps['in']):.3f}", '-i', clip['path'], '-vf', vf,
                        '-frames:v', str(ctx.n), '-f', 'rawvideo', '-'], capture_output=True)
    arr = np.frombuffer(p.stdout, np.uint8); got = arr.size // (FW * FH * 3)
    fr = list(arr[:got * FW * FH * 3].reshape(got, FH, FW, 3))
    while fr and len(fr) < ctx.n: fr.append(fr[-1])
    return fr, (s, int(round(x * s)), int(round(y * s)))


# ======================================================================
# D7 屏幕替身里下 🍊 雨并堆满（原片镜 3 f56-f84，手机锁屏里橘子雨，实测见 a3_autumn.md 3.6 和本文件 RAIN_* 注释）
# 素材里没有手拿手机时，找画面里最像「一块屏幕 / 一个框 / 一个容器」的东西当屏幕，按真实轮廓裁切、按透视跟踪：
#   手机/电脑/电视屏幕 → 镜子 → 窗户、画框、海报 → 杯子、碗、篮子 → 都没有就把整个画面当屏幕（堆在画面底边）
# ======================================================================
STANDIN = (('屏幕', ['phone', 'smartphone', 'cell phone', 'laptop', 'computer monitor', 'television', 'tv screen'], 0.035),
           ('镜子', ['mirror', 'convex mirror', 'round mirror'], 0.04),
           ('窗框画框', ['window', 'picture frame', 'painting', 'poster'], 0.03),
           ('容器', ['cup', 'glass', 'plastic cup', 'mug', 'bowl', 'basket'], 0.0))   # 第三列：内缩（边框、手机黑边）占物体短边的比例
POURERS = ['pitcher', 'jug', 'teapot', 'kettle', 'bottle']   # 正在往下倒东西的器皿（壶、瓶）：橘子从它的嘴里倒出来
VESSEL_ZH = {'cup': '杯子', 'glass': '玻璃杯', 'plastic cup': '塑料杯', 'mug': '马克杯', 'bowl': '碗', 'basket': '篮子',
             'pitcher': '壶', 'jug': '壶', 'teapot': '茶壶', 'kettle': '水壶', 'bottle': '瓶子'}
CUP_D, CUP_FILL, CUP_WALL = 0.17, 0.65, 0.38   # 杯中橘子直径 / 杯口宽；堆到杯身高度的比例；透明杯壁盖回橘子上的不透明度
CUP_RC = 0.56                     # 杯里装得比屏幕里紧：碰撞半径 / 橘身直径
RAIN_D = 0.20                     # 橘身直径 / 屏幕宽（f80 屏宽 368px、橘身 72px）
RAIN_D_CLAMP = (0.05, 0.09)       # 替身偏大时橘子不超过画宽 9%
RAIN_BIG_D, RAIN_BIG_H = 0.10, 0.33  # 替身占画面 45% 以上（铺满画面的镜子、整个画面）：橘子画宽 10%，堆高不超过画面 1/3
RAIN_RC = 0.66                    # 碰撞半径 / 橘身直径：原片堆得松（横向相切、竖向行距约 1.3 个橘身），叶子互相支着
RAIN_V0, RAIN_G = 0.07, 0.0025    # 初速（屏高/帧）、重力（屏高/帧²）：f70-f73 空中的橘子每帧下落屏高 6-8%，f70 第一批落到底
# 累计落入个数（原片帧号，按原片屏幕面积 1×2.2 屏宽 = 55 个橘身²），f62 亮屏时上半屏已有 7 个，f80 屏内约 24 个、堆高约 70%
RAIN_COUNT = [(55, 0), (62, 8), (66, 12), (70, 16), (72, 19), (74, 21), (76, 23), (80, 25), (85, 27)]
RAIN_FADE = (0.25, 0.5, 0.8, 1.0)  # f62-f65 屏幕从暗到亮，橘子一起亮起来
RAIN_MIN_N = 18                    # 不是杯子时最少下多少个（原片 f80 屏内约 24 个）
RAIN_ORIGIN, RAIN_PRE = 62, 7      # 轨道开始 = 原片 f62；雨在亮屏前 7 帧（f55）就开始下，f62 上半屏已有 7 个


def _fit_quad(m):
    """把手机、屏幕这类四边形物体的蒙版拟合成四个角（多边形逼近不出四个角时退回最小外接矩形）。"""
    cs, _ = cv2.findContours((m > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs: return None
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    peri = cv2.arcLength(hull, True); q = None
    for eps in np.linspace(0.02, 0.12, 11):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4: q = ap.reshape(4, 2).astype(np.float32); break
    if q is None: q = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
    # 排成屏幕的 左上、右上、右下、左下：屏幕「下」= 两条轴里更接近画面竖直向下的那条
    c = q.mean(axis=0); ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]); q = q[np.argsort(ang)]
    e1, e2 = q[1] - q[0], q[2] - q[1]
    down = e1 if abs(e1[1]) / (np.linalg.norm(e1) + 1e-6) > abs(e2[1]) / (np.linalg.norm(e2) + 1e-6) else e2
    if down[1] < 0: down = -down
    right = np.array([down[1], -down[0]])
    s = [(p - c) @ right for p in q]; t = [(p - c) @ down for p in q]
    tl = min(range(4), key=lambda i: s[i] + t[i]); tr = min(range(4), key=lambda i: -s[i] + t[i])
    br = min(range(4), key=lambda i: -s[i] - t[i]); bl = min(range(4), key=lambda i: s[i] - t[i])
    if len({tl, tr, br, bl}) < 4: return None
    return np.array([q[tl], q[tr], q[br], q[bl]], np.float32)


def _surface(seg, hull):
    """镜子、画框的「面」：抠图常只抠出一圈外框（木框、金边），凸包把框和框外的墙一起包了进去。
    凸包里没被抠图盖住、又不碰凸包边的那块大洞就是镜面/画心；外形接近椭圆（圆镜、椭圆镜）就用拟合的椭圆，边缘干净。
    抠出来的本来就是整块镜面（没有洞）时原样返回凸包。"""
    hole = (hull > 0) & (cv2.dilate(seg, np.ones((5, 5), np.uint8)) == 0)
    n_, lab, st, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), 8)
    rim = cv2.morphologyEx(hull, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    best = None
    for i in range(1, n_):
        if st[i, 4] < 0.15 * hull.sum(): continue
        comp = lab == i
        if (comp & rim).sum() > 0.15 * cv2.arcLength(cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0], True):
            continue                                     # 洞的一大圈贴着凸包边：是框外的墙角，不是框里的面
        if best is None or st[i, 4] > st[best, 4]: best = i
    if best is None: return hull
    face = np.zeros_like(hull)
    cv2.fillConvexPoly(face, cv2.convexHull(np.argwhere(lab == best)[:, ::-1].astype(np.int32)), 1)
    cs, _ = cv2.findContours(face, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    if len(c) >= 5:
        el = np.zeros_like(hull); cv2.ellipse(el, cv2.fitEllipse(c), 1, -1)
        if (el & face).sum() / max(1, (el | face).sum()) > 0.9: face = el * (hull > 0)
    return face


def _vblur(img, L):
    """竖向运动模糊（预乘 alpha），L 像素。"""
    if L < 1.5: return img
    a = np.array(img).astype(np.float32); a[..., :3] *= a[..., 3:4] / 255
    pad = int(L) + 1
    a = np.pad(a, ((pad, pad), (0, 0), (0, 0)))
    k = np.ones((int(L) | 1, 1), np.float32) / (int(L) | 1)
    a = cv2.filter2D(a, -1, k)
    rgb = a[..., :3] / np.maximum(a[..., 3:4], 1e-3) * 255
    return Image.fromarray(np.dstack([rgb, a[..., 3]]).clip(0, 255).astype(np.uint8), 'RGBA')


class ScreenRain(Track):
    """D7：在镜头位里找屏幕或屏幕替身，橘子雨在它的真实轮廓里落下、按简单 2D 物理（圆形刚体、重力、和边界及彼此碰撞）堆起来，
    再按跟踪到的透视贴回画面，严格裁在轮廓里、被挡在前景后面。spec 可写 emoji（默认 🍊）。"""

    def __init__(self, spec, env):
        super().__init__(spec, env)
        self.emoji = spec.get('emoji', '🍊')

    def slot_ready(self, ctx, rel):
        if rel != 0: return
        w, h = self.w, self.h
        k0 = max(0, min(ctx.n - 1, int(round((self.t0 - ctx.s['t0']) * FPS))))
        k1 = max(k0 + 1, min(ctx.n, int(round((self.t1 - ctx.s['t0']) * FPS))))
        found = self._find(ctx, k0, k1)
        if found[0] is None:
            print(f'开场/包装 D7 屏幕橘子雨：{found[1]}，不画', flush=True); return
        kind, cont, H0, sim, quads, obj, ex = found
        print(f'开场/包装 D7 屏幕橘子雨：屏幕替身 = {kind}', flush=True)
        res = self._rain(ctx, k0, k1, cont, H0, sim, quads, obj, ex)
        if res: print(f'开场/包装 D7 屏幕橘子雨：共 {res[0]} 个，原片 f80 那一刻堆高占替身 {res[1]:.0%}、占画面 {res[2]:.0%}', flush=True)

    # ---------- 找屏幕替身：返回 (名称, 容器蒙版[sim], sim→成片第 k0 帧的 3×3 矩阵, (Ws,Hs,pad), 每帧平面跟踪四角, 前景遮挡蒙版函数) ----------
    def _find(self, ctx, k0, k1):
        w, h = self.w, self.h
        full, (fs, cx0, cy0) = _full_frames(ctx) if perceive.available() else (None, (1, 0, 0))
        pick = None
        if full:
            FH, FW = full[0].shape[:2]
            det = _detect([full[k0]], [l for _, ls, _ in STANDIN for l in ls] + POURERS + ['person', 'hand'], conf=0.12)
            objs = det[0] if det else []
            def to_crop(b):                              # 完整画面归一化框 → 3:4 画面归一化框
                return [(b[0] * FW - cx0) / layers.MW, (b[1] * FH - cy0) / layers.MH, (b[2] * FW - cx0) / layers.MW, (b[3] * FH - cy0) / layers.MH]
            A0 = ctx.mats[min(k0, len(ctx.mats) - 1)] if ctx.mats is not None else None
            def vis_frac(box):                           # 这个框加上运镜后在成片第 k0 帧里看得见的面积占画面的比例
                b = to_crop(box)
                pts = np.float32([[b[0] * w, b[1] * h], [b[2] * w, b[1] * h], [b[2] * w, b[3] * h], [b[0] * w, b[3] * h]])
                if A0 is not None: pts = pts @ np.float32(A0[:, :2]).T + np.float32(A0[:, 2])
                m_ = np.zeros((h // 8, w // 8), np.uint8); cv2.fillConvexPoly(m_, (pts / 8).astype(np.int32), 1)
                return float(m_.mean())
            def crop(ms):                                # 完整画面蒙版 → 3:4 画面蒙版（MW×MH）
                return np.stack([cv2.copyMakeBorder(m_, 0, max(0, cy0 + layers.MH - FH), 0, max(0, cx0 + layers.MW - FW), cv2.BORDER_CONSTANT)
                                 [cy0:cy0 + layers.MH, cx0:cx0 + layers.MW] for m_ in ms])
            # 理想的屏幕替身占画面 5%-30%：先按大小分档（合适 → 偏大 → 偏小 → 铺满画面），同档再按 屏幕 → 镜子 → 画框 → 容器
            def band(a): return 0 if 0.05 <= a <= 0.30 else 1 if a <= 0.45 and a > 0.30 else 2 if a < 0.05 else 3
            def edges(box):                              # 框贴着几条画面边（被画面切掉的东西不像一块完整的屏幕）
                b = to_crop(box); return (b[0] < 0.01) + (b[1] < 0.01) + (b[2] > 0.99) + (b[3] > 0.99)
            vessels = [o for o in objs if o['label'] in STANDIN[3][1] + POURERS and o['conf'] >= 0.2]
            def pourer(o):                               # 下面还有别的容器 = 它是正在倒的那个，不是接的
                b = o['box']
                return any(v is not o and (v['box'][1] + v['box'][3]) / 2 > b[3] - 0.25 * (b[3] - b[1])
                           and min(b[2], v['box'][2]) - max(b[0], v['box'][0]) > -0.1 for v in vessels)
            cands, too_big = [], []
            for ti, (name, labs, inset) in enumerate(STANDIN):
                for o in objs:
                    if o['label'] not in labs or o['conf'] < 0.2: continue
                    if ti == 3 and pourer(o): continue
                    a = vis_frac(o['box'])
                    if a >= 0.015: cands.append((min(3, band(a) + (edges(o['box']) >= 2)), ti, o))
            for _, ti, o in sorted(cands, key=lambda c: (c[0], c[1], -c[2]['conf'])):
                segs = _segment(full[k0:k1], o['box'])
                if segs is not None and (segs[0] > 127).mean() > 0.005:
                    # 镜面、屏幕里的倒影和画面内容会让抠图碎成块：取主要的几块，补成凸包，再限制在检测框里（略放大）
                    b = o['box']; bx = np.zeros((FH, FW), np.uint8)
                    cv2.rectangle(bx, (int((b[0] - 0.03) * FW), int((b[1] - 0.03) * FH)), (int((b[2] + 0.03) * FW), int((b[3] + 0.03) * FH)), 1, -1)
                    hulls = []
                    for m_ in segs:
                        mb = cv2.morphologyEx((m_ > 127).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
                        n_, lab, st, _ = cv2.connectedComponentsWithStats(mb, 8)
                        hm = np.zeros_like(mb)
                        if n_ > 1:
                            big = st[1:, 4].max()
                            pts = np.concatenate([np.argwhere(lab == i)[:, ::-1] for i in range(1, n_) if st[i, 4] >= 0.1 * big])
                            cv2.fillConvexPoly(hm, cv2.convexHull(pts.astype(np.int32)), 1)
                        hm = hm * bx
                        if ti in (1, 2) and n_ > 1: hm = _surface(mb, hm)      # 镜子、画框只要框里的面，不要框和框外的墙
                        hulls.append(hm * 255)
                    obj = crop(hulls)
                    # 挡在替身前面的人、手（框和替身重叠、又不在替身框里面 = 前景，不是倒影）：逐帧抠出来，橘子躲在它们后面
                    occ = [o2['box'] for o2 in objs if o2['label'] == 'person' and o2['conf'] >= 0.25
                           and _box_iou_in(o2['box'], o['box']) > 0.1 and _box_iou_in(o2['box'], o['box']) < 0.93][:2]
                    # 伸进替身前面的手（和前景人的框相交）也是前景，即使整只手都在替身框里
                    occ += [o2['box'] for o2 in objs if o2['label'] == 'hand' and o2['conf'] >= 0.15
                            and any(_box_iou_in(o2['box'], b2) > 0.05 for b2 in occ)][:1]
                    fgm = None
                    for ob in occ:
                        sg = _segment(full[k0:k1], ob)
                        if sg is not None: fgm = crop(sg) if fgm is None else np.maximum(fgm, crop(sg))
                    obj = np.concatenate([np.repeat(obj[:1], k0, 0), obj]) if k0 else obj
                    mv = layers.mask_at({'o': obj}, 'o', k0, ctx.mats[min(k0, len(ctx.mats) - 1)] if ctx.mats is not None else None, w, h)
                    a_ = float((mv > 0.5).mean())
                    if a_ > 0.45:                          # 面本身铺满大半个画面：橘子会堆满整个画面，换下一个替身
                        too_big.append(f'{STANDIN[ti][0]}（{a_:.0%}）'); continue
                    if a_ >= 0.015:                        # 加上运镜后还看得见，才用它
                        pick = (ti, obj, fgm, a_, occ, o); break
        pad_ = lambda a: np.concatenate([np.repeat(a[:1], k0, 0), a]) if k0 else a
        if pick is None:
            # 没有大小合适的屏幕替身就不画：拿整个画面或铺满画面的大镜子当屏幕，橘子会堆满整个画面、盖住人
            why = f"替身都太大（{'、'.join(too_big)}，超过画面 45%）" if full and too_big else '素材里没找到屏幕/镜子/画框/容器'
            return None, why
        people = None
        if full:
            # 替身里、替身前的人（镜子里映出来的也算）挡在橘子前面：雨从人后面落、堆在人后面，不盖脸
            used, cb = pick[4], pick[5]['box']
            ps_ = [o2['box'] for o2 in objs if o2['label'] == 'person' and o2['conf'] >= 0.3 and 0.01 <= vis_frac(o2['box']) <= 0.5
                   and _box_iou_in(o2['box'], cb) > 0.1 and not any(_box_iou_in(o2['box'], u) > 0.8 for u in used)][:3]
            for ob in ps_:
                sg = _segment(full[k0:k1], ob)
                if sg is not None: people = crop(sg) if people is None else np.maximum(people, crop(sg))
        def maskfn(arr):
            if arr is None: return None
            arr = pad_(arr)
            return lambda k: layers.mask_at({'o': arr}, 'o', k, ctx.mats[min(k, len(ctx.mats) - 1)] if ctx.mats is not None else None, w, h)
        ti, obj, fgm, frac, _, chosen = pick
        if people is not None: fgm = people if fgm is None else np.maximum(fgm, people)
        name, _, inset = STANDIN[ti]
        def objm(k):                                     # 物体第 k 帧蒙版，成片坐标、加了运镜
            return layers.mask_at({'o': obj}, 'o', k, ctx.mats[min(k, len(ctx.mats) - 1)] if ctx.mats is not None else None, w, h)
        fg = maskfn(fgm)                                 # 前景遮挡物第 k 帧蒙版
        m0 = objm(k0)
        m0b = (m0 > 0.5).astype(np.uint8)
        n_, lab, st, _ = cv2.connectedComponentsWithStats(m0b, 8)
        if n_ > 2: m0b = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
        ys, xs = np.nonzero(m0b)
        short = min(np.ptp(xs), np.ptp(ys)) + 1
        if ti == 3:
            return self._cup(ctx, k0, k1, m0b, frac, fg, chosen, objs, full, crop, to_crop, A0)
        quad = _fit_quad(m0b) if ti == 0 else None
        if quad is not None:
            # 手机/屏幕：拉正成矩形，在屏幕自己的坐标系里下雨（雨顺着屏幕的上下方向落，和原片一样）
            wq = (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2
            hq = (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2
            sc = float(np.clip(500 / max(wq, 1), 1.0, 3.0))
            Ws, Hs = int(wq * sc), int(hq * sc)
            ins = inset * min(wq, hq) * sc
            pad = int(0.6 * Ws)
            src = np.float32([[ins, pad + ins], [Ws - ins, pad + ins], [Ws - ins, pad + Hs - ins], [ins, pad + Hs - ins]])
            H0 = cv2.getPerspectiveTransform(src, quad)
            cont = np.zeros((pad + Hs, Ws), np.uint8)
            r = int(0.13 * (Ws - 2 * ins))
            pts = src.astype(np.int32)
            cv2.rectangle(cont, (pts[0][0] + r, pts[0][1]), (pts[2][0] - r, pts[2][1]), 1, -1)
            cv2.rectangle(cont, (pts[0][0], pts[0][1] + r), (pts[2][0], pts[2][1] - r), 1, -1)
            for cx, cy in ((pts[0][0] + r, pts[0][1] + r), (pts[1][0] - r, pts[1][1] + r), (pts[2][0] - r, pts[2][1] - r), (pts[3][0] + r, pts[3][1] - r)):
                cv2.circle(cont, (int(cx), int(cy)), r, 1, -1)
            tq = quad
        else:
            # 镜子、窗、画框、容器：按真实轮廓（内缩掉边框），重力朝画面下方
            er = int(inset * short)
            mm = cv2.erode(m0b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er + 1, 2 * er + 1))) if er > 0 else m0b
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            pad = int(0.25 * w)
            H0 = np.array([[1, 0, x0], [0, 1, y0 - pad], [0, 0, 1]], np.float64)
            cont = np.zeros((pad + y1 - y0, x1 - x0), np.uint8); cont[pad:] = mm[y0:y1, x0:x1]
            Ws, Hs = x1 - x0, y1 - y0
            bx0, by0, bx1, by1 = max(x0, 0), max(y0, 0), min(x1, w - 1), min(y1, h - 1)
            ix, iy = 0.08 * (bx1 - bx0), 0.08 * (by1 - by0)
            tq = np.float32([[bx0 + ix, by0 + iy], [bx1 - ix, by0 + iy], [bx1 - ix, by1 - iy], [bx0 + ix, by1 - iy]])
        quads = layers.plane_track(ctx.frames, tq, k0)
        # 只在整段都留在画面里的那部分堆：后面运镜把画面推走的部分映回第 k0 帧，和容器求交，免得堆底被推出画面
        Hi0 = np.linalg.inv(H0)
        vis = np.ones_like(cont)
        frame_poly = np.float32([[2, 2], [w - 3, 2], [w - 3, h - 3], [2, h - 3]]).reshape(-1, 1, 2)
        for k in range(k0, k1, 2):
            P = cv2.getPerspectiveTransform(np.float32(quads[k0]), np.float32(quads[k]))
            poly = cv2.perspectiveTransform(frame_poly, Hi0 @ np.linalg.inv(P)).reshape(-1, 2)
            v = np.zeros_like(cont); cv2.fillConvexPoly(v, poly.astype(np.int32), 1)
            vis &= v
        cont = cont * vis
        cont[:pad] = 0
        return (name + f'（占画面 {frac:.0%}）' + ('，前景有遮挡' if fgm is not None else '')
                + ('，人物挡在橘子前' if people is not None else ''),
                cont, H0, (Ws, Hs, pad), quads, fg, dict(big=False))

    # ---------- 容器（杯子、碗、篮子）：橘子穿过杯口掉进去，在杯里堆到 6-7 成；有人在往里倒东西时，从壶嘴顺着倒出来 ----------
    def _cup(self, ctx, k0, k1, m0b, frac, fg, chosen, objs, full, crop, to_crop, A0):
        w, h = self.w, self.h
        ys, xs = np.nonzero(m0b)
        ytop, ybot = ys.min(), ys.max()
        # 杯口：杯身上 30% 里最宽的那一行是杯口椭圆的长轴；椭圆半短轴 = 这一行到轮廓最高点的距离（透视俯角越大越扁）
        rows = range(ytop, ytop + max(2, int(0.3 * (ybot - ytop))))
        wid = [(m0b[y].sum(), y) for y in rows]
        wmax, yw = max(wid)
        xr = np.nonzero(m0b[yw])[0]
        cx, a = (xr.min() + xr.max()) / 2, (xr.max() - xr.min()) / 2
        b = float(np.clip(yw - ytop, 0.12 * a, 0.5 * a)); cy = max(float(yw), ytop + b)
        # 杯里：杯身轮廓内缩一层杯壁，杯口中线以下
        t = max(2, int(0.05 * a))
        inner = cv2.erode(m0b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * t + 1, 2 * t + 1)))
        cont = inner.copy(); cont[:int(cy)] = 0
        rim = np.zeros_like(m0b); cv2.ellipse(rim, (int(cx), int(cy)), (int(a), int(b)), 0, 0, 360, 1, -1)
        wall = m0b * (1 - rim)                          # 杯壁和杯身正面：橘子在杯里时隔着它看
        solid = m0b * (1 - inner); solid[:int(cy)] = 0  # 碰撞用的杯壁和杯底（杯口中线以上敞开，橘子从杯口掉进去）
        # 倒东西的器皿：在杯子上方、和杯口横向重叠的壶/瓶/碗，抠出来取离杯口最近的点当壶嘴
        spout, src_name = None, ''
        cb = chosen['box']
        for o in sorted(objs, key=lambda o: -o['conf']):
            ob = o['box']
            if o is chosen or o['conf'] < 0.2 or o['label'] not in POURERS + STANDIN[3][1]: continue
            if (ob[1] + ob[3]) / 2 >= cb[1] or min(ob[2], cb[2]) - max(ob[0], cb[0]) < -0.1: continue
            sg = _segment(full[k0:k1], ob)
            if sg is None: continue
            pm = (layers.mask_at({'o': crop(sg[:1])}, 'o', 0, A0, w, h) > 0.5).astype(np.uint8)
            # 抠出来的壶常连着细细的液体流：开运算去掉流，只留壶身，壶嘴 = 壶身上离杯口最近、又在杯口上方的点
            body = cv2.morphologyEx(pm, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.08 * w) | 1,) * 2))
            body[int(max(0, cy - b - 0.3 * a)):] = 0
            py, px = np.nonzero(body if body.any() else pm)
            if not len(px): continue
            i = int(np.argmin(np.hypot(px - cx, py - cy)))
            spout, src_name = (float(px[i]), float(py[i])), o['label']; break
        quads = layers.plane_track(ctx.frames, np.float32([[cx - a, cy - b], [cx + a, cy - b], [cx + a, ybot], [cx - a, ybot]]), k0)
        zh = lambda l: VESSEL_ZH.get(l, l)
        name = (f'容器（{zh(chosen["label"])}，占画面 {frac:.0%}），杯口宽 {2 * a / w:.0%} 画宽'
                + (f'，橘子从正在倒的{zh(src_name)}嘴里倒出来' if spout else '，橘子从上方落进杯口'))
        return name, cont, np.eye(3), (w, h, 0), quads, fg, dict(big=False, cup=dict(cx=cx, cy=cy, a=a, b=b, hc=ybot - cy, spout=spout, wall=wall, solid=solid))

    # ---------- 物理 + 逐帧画 ----------
    def _rain(self, ctx, k0, k1, cont, H0, sim, quads, fgf, ex):
        w, h = self.w, self.h
        Ws, Hs, pad = sim
        if cont.sum() < 100: return
        ys, xs = np.nonzero(cont)
        cw, ch = np.ptp(xs) + 1, np.ptp(ys) + 1
        sc = float(np.linalg.norm(np.linalg.inv(H0)[:2, :2] @ np.array([1.0, 0.0])))      # sim 像素 / 成片像素
        big, cup = ex.get('big'), ex.get('cup')
        d = RAIN_D * cw
        if cup: d = CUP_D * 2 * cup['a']
        elif big: d = RAIN_BIG_D * w * sc
        elif cw > 0.6 * w * sc: d = float(np.clip(d, RAIN_D_CLAMP[0] * w * sc, RAIN_D_CLAMP[1] * w * sc))
        rc = (CUP_RC if cup else RAIN_RC) * d
        # 开口朝上：容器上方（每一列容器最高点以上）都能通过，其他地方是墙
        top = np.full(cont.shape[1], -1)
        colany = cont.any(axis=0); top[colany] = cont.argmax(axis=0)[colany]
        allowed = cont.copy()
        rows = np.arange(cont.shape[0])[:, None]
        allowed |= ((rows < top[None, :]) & colany[None, :]).astype(np.uint8)
        if cup: allowed = (1 - cup['solid']).astype(np.uint8)        # 杯子外面都是空中：从壶嘴斜着落进来也行，没接住的从杯外掉出画面
        PADW = int(2 * d)
        al = np.pad(allowed, ((PADW, 0), (PADW, PADW)))
        al[:PADW, PADW:-PADW] = al[PADW:PADW + 1, PADW:-PADW]
        sdf = cv2.distanceTransform(al, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - al, cv2.DIST_L2, 5)
        sdf = cv2.GaussianBlur(sdf, (0, 0), 2)
        gy, gx = np.gradient(sdf)
        Hh, Ww = sdf.shape

        def wall(p):
            xi = np.clip((p[:, 0] + PADW).astype(int), 0, Ww - 1); yi = np.clip((p[:, 1] + PADW).astype(int), 0, Hh - 1)
            s = sdf[yi, xi]; g = np.stack([gx[yi, xi], gy[yi, xi]], 1)
            g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
            return s, g

        area = cont.sum() / d ** 2
        cnt_scale = max(area / 55.0, RAIN_MIN_N / RAIN_COUNT[-1][1])      # 原片一屏约 24 个堆到七成，替身量小了也至少下 RAIN_MIN_N 个
        bottom = ys.max()
        if big:
            # 替身铺满画面时按「一块小屏幕」的量：堆高不超过画面 1/3，个数按一行能放几个、能堆几行估，20-28 个
            per_row = max(1.0, cw / (2 * rc)); rows_ = (RAIN_BIG_H * h * sc - rc) / (1.85 * rc) + 1     # 松散堆积行距约 1.85 个碰撞半径
            cnt_scale = float(np.clip(per_row * rows_ * 0.95, 20, 28)) / RAIN_COUNT[-1][1]
        if cup:
            # 杯里堆到杯身 6-7 成：杯底往上 65% 那段杯内面积 × 随机堆积密度 1.0 ÷ 一个橘子（碰撞圆）的面积
            fill = cont[int(bottom - CUP_FILL * cup['hc']):int(bottom) + 1].sum()
            cnt_scale = float(np.clip(1.0 * fill / (math.pi * rc * rc), 4, 30)) / RAIN_COUNT[-1][1]
        rng = np.random.default_rng(7)
        lanes = np.nonzero(colany & (cont.sum(axis=0) > 1.2 * d))[0]
        if not len(lanes): lanes = np.nonzero(colany)[0]
        lanes = lanes[(lanes > xs.min() + rc) & (lanes < xs.max() - rc)] if len(lanes) > 10 else lanes
        P = np.zeros((0, 2)); V = np.zeros((0, 2)); ANG = np.zeros(0); BIRTH = []
        Hc = h if cup else ch
        v0, g = RAIN_V0 * Hc, RAIN_G * Hc
        f_start = RAIN_ORIGIN - RAIN_PRE
        spawned, pile80 = 0, 0.0
        frames_out = {}
        nf = (k1 - k0) + RAIN_PRE
        for i in range(nf):
            fo = f_start + i                                   # 原片帧号
            want = int(round(interp_track(RAIN_COUNT, fo) * cnt_scale))
            while cup and spawned < want:
                if cup['spout']:
                    # 从壶嘴出来，抛物线落到杯口里
                    x, y = cup['spout'][0] + rng.uniform(-0.1, 0.1) * d, cup['spout'][1] + rng.uniform(-0.1, 0.1) * d
                    # 壶嘴在哪一侧，落点就偏向杯口另一侧，抛物线不会擦着近侧杯沿掉到杯外
                    side = 1.0 if cup['spout'][0] < cup['cx'] else -1.0
                    tx = cup['cx'] + side * rng.uniform(-0.1, 0.4) * cup['a']; dy = cup['cy'] - y
                    T = float(np.clip(math.sqrt(2 * max(dy, 1.0) / g) * 0.6, 3, 10))
                    vx, vy = (tx - x) / T, max(0.0, (dy - 0.5 * g * T * T) / T)      # 倒出来只往下走
                else:
                    x, y, vx, vy = cup['cx'] + rng.uniform(-0.6, 0.6) * cup['a'], -1.0 * d, 0.0, v0
                P = np.vstack([P, [x, y]]); V = np.vstack([V, [vx, vy]])
                ANG = np.append(ANG, rng.uniform(-14, 14)); BIRTH.append(fo); spawned += 1
            while spawned < want:
                # 分层随机：把开口横向分成若干道，新橘子落在离最近几个新橘子最远的道上
                cand = rng.choice(lanes, size=min(12, len(lanes)))
                ys_ = [top[int(c)] - rc - rng.uniform(0, 1.0 * d) for c in cand]
                # 离空中已有的橘子最远的位置（原片雨点疏密均匀、空中不互相碰）
                def gap(c, y_):
                    air = P[P[:, 1] < y_ + 3 * d] if len(P) else P
                    return np.min(np.hypot(air[:, 0] - c, air[:, 1] - y_)) if len(air) else 1e9
                def low(c):                              # 这一列已经堆到多高（越低越优先，免得堆成一根柱子）
                    near = P[np.abs(P[:, 0] - c) < 0.8 * d] if len(P) else P
                    return bottom - near[:, 1].min() if len(near) else 0.0
                j_ = max(range(len(cand)), key=lambda i_: gap(cand[i_], ys_[i_]) - (2.0 * low(cand[i_]) if big else 0))
                x, y = cand[j_], ys_[j_]
                P = np.vstack([P, [x + rng.uniform(-0.15, 0.15) * d, y]]); V = np.vstack([V, [0, v0]])
                ANG = np.append(ANG, rng.uniform(-14, 14)); BIRTH.append(fo); spawned += 1
            contact = np.zeros(len(P), bool)          # 被下面的东西（底边、别的橘子）托住
            for _ in range(4):                                 # 每帧 4 个子步
                P0 = P.copy()
                V[:, 1] += g / 4; P = P + V / 4
                for _ in range(4):
                    if len(P) > 1:
                        dv = P[:, None, :] - P[None, :, :]; dist = np.linalg.norm(dv, axis=2) + np.eye(len(P)) * 1e9
                        ov = np.clip(2 * rc - dist, 0, None)
                        if cup:                                # 从壶嘴一串倒出来时在空中互相穿过，进了杯口、离开壶嘴 3 帧以上才互相挤
                            inn = (P[:, 1] > cup['cy'] - rc) & (fo - np.array(BIRTH) >= 3); ov = ov * (inn[:, None] & inn[None, :])
                        if (ov > 0).any():
                            corr = (dv / dist[..., None] * (ov / 2)[..., None]).sum(axis=1)
                            P = P + corr; contact |= corr[:, 1] < -0.05 * rc
                    s_, gr = wall(P)
                    bad = s_ < rc
                    if bad.any():
                        P[bad] += gr[bad] * (rc - s_[bad])[:, None]; contact |= bad & (gr[:, 1] < -0.7)     # 只有接近水平的底边托得住，斜边上会滑
                V = (P - P0) * 4
                # 互相挤出来的速度封顶：不往上弹、横向不超过 0.6 个橘子/帧（空中穿插的两个同时进杯口时会深度重叠，不封顶会被弹飞）
                V[:, 1] = np.maximum(V[:, 1], -0.15 * d); V[:, 0] = np.clip(V[:, 0], -0.6 * d, 0.6 * d)
                V[contact] *= 0.82                             # 落地互相挤住，不弹
                V[contact, 0] += rng.normal(0, 0.02 * d, int(contact.sum()))     # 正好叠在别人头顶时会往一边滑下去，不立成柱子
            spd = np.linalg.norm(V, axis=1)
            V[contact & (spd < 0.03 * d)] = 0
            ANG[contact] += np.degrees(V[contact, 0] / rc) * 0.6        # 落地后跟着横向挤动滚一点
            k = k0 + i - RAIN_PRE
            if k >= k0: frames_out[k] = (P.copy(), V.copy(), ANG.copy(), fo - np.array(BIRTH, float))
            if fo <= 80:
                xi_ = np.clip(P[:, 0].astype(int), 0, cont.shape[1] - 1) if len(P) else P; yi_ = np.clip(P[:, 1].astype(int), 0, cont.shape[0] - 1) if len(P) else P
                still = (np.linalg.norm(V, axis=1) < 0.25 * d) & (cont[yi_, xi_] > 0 if len(P) else np.zeros(0, bool))
                pile80 = (bottom - P[still, 1].min() + rc) / ch if still.any() else 0.0
        # 贴图：整个 emoji 高 = 1.11 × 橘身直径（叶子），预先缓存不同角度、模糊长度
        sprite = orange_img(self.emoji, 1.11 * d)
        sp_cache = {}
        def spr(a, L, z=1.0):
            key = (int(round(a / 4)) * 4, int(round(L / 3)) * 3, round(z, 1))
            if key not in sp_cache:
                im = sprite if key[2] >= 1 else sprite.resize((max(1, int(sprite.width * key[2])), max(1, int(sprite.height * key[2]))), Image.LANCZOS)
                sp_cache[key] = _vblur(im, key[1]).rotate(-key[0], resample=Image.BICUBIC, expand=True)
            return sp_cache[key]
        contf = cv2.GaussianBlur((allowed if cup else cont).astype(np.float32), (0, 0), 0.8 * max(1.0, sc))
        H0f = np.asarray(H0, np.float64)
        for k in range(k0, k1):
            Pk, Vk, Ak, Gk = frames_out[k]
            canvas = Image.new('RGBA', (cont.shape[1], cont.shape[0]), (0, 0, 0, 0))
            for (x, y), (vx, vy), a, age in zip(Pk, Vk, Ak, Gk):
                if y < -d: continue
                L = min(0.28 * vy, 0.3 * d) if vy > 0.15 * d else 0      # 空中的橘子竖向拖影（f70-f73 约 0.25 个橘身，叶子被拉成一条）
                z = min(1.0, 0.45 + 0.2 * age) if cup and cup['spout'] else 1.0   # 从壶嘴挤出来：头 3 帧由小变大
                paste(canvas, spr(a, L, z), (x, y))
            arr = np.array(canvas).astype(np.float32)
            arr[..., 3] *= contf
            arr[..., :3] *= arr[..., 3:4] / 255
            if sc > 1.2: arr = cv2.GaussianBlur(arr, (0, 0), 0.45 * sc)
            Hk = H0f if quads is None else cv2.getPerspectiveTransform(np.float32(quads[k0]), np.float32(quads[k])) @ H0f
            out = cv2.warpPerspective(arr, Hk, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            out = cv2.GaussianBlur(out, (0, 0), 1.0 * self.S)         # 原片屏里的橘子是随录屏放大过的，边缘发软
            a = out[..., 3:4] / 255
            if fgf is not None:                                # 挡在替身前面的东西（人头、手臂）把橘子盖住
                om = fgf(k)
                if om is not None:
                    om = 1 - cv2.GaussianBlur(om, (0, 0), 1.0 * self.S)
                    a = a * om[..., None]; out[..., :3] *= om[..., None]
            j = k - k0
            fade = RAIN_FADE[j] if j < len(RAIN_FADE) and not cup else 1.0     # 杯子不是屏幕，不用「亮屏」淡入
            f = ctx.frames[k].astype(np.float32)
            if fade < 1.0:                                     # 「亮屏」：替身区域（镜面、画框）和橘子一起从暗到亮，不只是橘子淡入
                reg = cv2.GaussianBlur(cv2.warpPerspective((cont > 0).astype(np.float32), Hk, (w, h)), (0, 0), 2.0 * self.S)[..., None]
                f = f * (1 - reg * (1 - fade))
            comp = f * (1 - a * fade) + out[..., :3] * fade
            if cup:
                # 透明杯：杯壁和杯里的饮料那一层画面按低不透明度盖回橘子上，橘子看起来是在杯子里面
                P_ = cv2.getPerspectiveTransform(np.float32(quads[k0]), np.float32(quads[k]))
                wl = cv2.GaussianBlur(cv2.warpPerspective(cup['wall'].astype(np.float32), P_, (w, h)), (0, 0), 1.5 * self.S)
                aw = (CUP_WALL * wl)[..., None] * a
                comp = comp * (1 - aw) + f * aw
            ctx.frames[k] = comp.clip(0, 255).astype(np.uint8)
        return spawned, pile80, pile80 * ch / (h * sc)

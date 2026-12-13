"""主体特效库：在一个镜头位内部改画面（受击红闪、主体闪白、全息分身、克隆拖尾、碎裂掉落、镜内滚转甩转）。

计划里每个镜头位写 "effects": [{"id": "C1", "t": 0.3, ...}]，t 是本镜头位第几秒开始；模板原片在这个位置用过的特效
（template.json 里 slot.effects 的 C 类）默认也会套上，plan.template_effects=false 可关。
特效在加好运镜之后、转场之前执行；要主体蒙版的自动抠，抠不到或抠到的不像主体就跳过，渲染日志里写明原因。
编号和参数对应 references/techniques.md（取自 ODD 原片逐帧测量，按 30fps、1080 宽换算）。
"""
import math
import cv2
import numpy as np
from transitions import _aff, _paste, _centroid, _bbox, _holo, _rainbow_edge, _blend_rgba, _mix, ease_in, ease_out, mask_issue, subject_issue


def _S(ctx): return ctx.w / 1080


def red_hit(ctx, k0, p):
    """C1 受击红闪（一年秋 1.0 秒、旷野 7.7 秒）：主体整块染红、纹理保留，持续 5-7 帧后一帧内硬关；
    颜色按原片实测换算：一年秋的猫（默认）是非线性高反差染色，暗部 (60,47,33)→(176,6,7) 近纯深红、中间调 (115,104,92)→(215,46,50)、
    白毛 (182,182,163)→(238,154,155) 粉红（一年秋 f36-f40）：R' = 255 - 0.0021·(255-R)²，G' = B' = 319·(亮度/255)²；
    style=deep 是旷野的腊肠犬，染成饱和深红（中位 (93,19,12)、亮部 (228,41,32)）。ghost=true 时右后方带一份偏移 4% 画宽、半透明的红色残影。"""
    n = int(p.get('frames', 5)); S = _S(ctx)
    deep = p.get('style') == 'deep'
    lo, gain = 0.0, 1.0
    m0 = ctx.mask('subject', k0)
    if not deep and m0 is not None and (m0 > 0.5).any():
        # 原片白猫亮度跨度大（深斑 47、白毛 180）才有深红 + 粉红的反差；主体自身反差小（暗色、单色毛）时先把它的 p5-p95 拉到 45-185
        L0 = (ctx.frames[k0].astype(np.float32) @ np.array((0.299, 0.587, 0.114), np.float32))[m0 > 0.5]
        p5, p95 = np.percentile(L0, (5, 95))
        if p95 - p5 < 140: gain = 140 / max(p95 - p5, 1.0); lo = p5 - 45 / gain
    for k in range(k0, min(k0 + n, ctx.n)):
        m = ctx.mask('subject', k, feather=8 * S)
        if m is None: return False
        f = ctx.frames[k]
        x = f.astype(np.float32)
        if deep:
            lum = x.mean(axis=2, keepdims=True)
            red = (lum / 255) ** 0.8 * np.array((250, 46, 36), np.float32) + np.array((20, 0, 0), np.float32)
        else:
            x = ((x - lo) * gain).clip(0, 255)
            lum = x[..., :1] * 0.299 + x[..., 1:2] * 0.587 + x[..., 2:3] * 0.114
            gb = np.minimum(255, 319 * (lum / 255) ** 2)
            red = np.concatenate([255 - 0.0021 * (255 - x[..., :1]) ** 2, gb, gb], axis=2)
        red = red.clip(0, 255).astype(np.uint8)
        if p.get('ghost'):
            A = _aff(0, 0, dx=0.04 * ctx.w, dy=0)
            ctx.frames[k] = _paste(f, red, m, A, 0.5)
            f = ctx.frames[k]
        ctx.frames[k] = _paste(f, red, m)
    return True


def white_flash(ctx, k0, p):
    """C2 主体闪白（苏州河 3.97 秒）：只把主体区域推到接近纯白，每次 1 帧，背景不动；间隔 6 帧再闪一次。"""
    for k in (k0, k0 + int(p.get('gap', 6))):
        if k >= ctx.n: break
        m = ctx.mask('subject', k, feather=1.5)
        if m is None: return False
        # 只闪最大的那一整块：主体被前景（车、人）挡碎时，碎块一起闪白会像渲染出错；碎得太厉害就不闪
        b = (m > 0.5).astype(np.uint8)
        n_, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
        if n_ > 2:
            big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            if st[big, cv2.CC_STAT_AREA] < 0.6 * b.sum(): return False
            m = m * cv2.GaussianBlur((lab == big).astype(np.float32), (0, 0), 1.5)
        ctx.frames[k] = _paste(ctx.frames[k], _mix(ctx.frames[k], (250, 250, 250), 0.9), m)
    return True


def holo_clones(ctx, k0, p):
    """C3 全息分身（moment f33-f55，23 帧，原片逐帧实测）：
    f33 本体右侧先冒出一根模糊的白绿光柱，f34-f35 左右两根，f36-f37 变亮、开始有人形；f38 成形为两个全息分身，
    中心在本体左右各约 20-25% 画宽、和本体同步迈腿，互不重叠；f51-f53 每帧向内靠约 5% 画宽；f54 合体，
    本体四周一圈 15-30px 柔和镭射光晕、两腿间残留彩色竖向拖影；f55 光晕转成更亮的白边，下一帧硬切。
    分身质感：蒙版先腐蚀再模糊成一团没有细节的人形，内部是 20-60px 的流动色斑（青白、纯白、紫、粉，交界一圈黄绿薄膜彩边），
    芯部半透明（正常叠加 55% 再滤色叠一层，像发光的油膜液体，透得出后面的景），外圈 15-25px 青白外发光用滤色（screen）加亮。"""
    n = int(p.get('frames', 23)); S = _S(ctx); h, w = ctx.h, ctx.w
    ks = list(range(k0, min(k0 + n, ctx.n)))
    if not ks or ctx.mask('subject', ks[0]) is None: return False
    rng = np.random.default_rng(p.get('seed', 3))
    flow = int(8 * S)                                        # 纹理每帧流动 8px
    pad = flow * n + 4

    def noise(cell):                                         # 竖向拉长 1.6 倍：原片色斑是顺着身体往下流的长条
        sm = rng.random((int((h + pad) / (cell * 1.6)) + 3, int((w + pad) / cell) + 3)).astype(np.float32)
        return cv2.resize(sm, (w + pad, h + pad), interpolation=cv2.INTER_CUBIC)
    m0 = ctx.mask('subject', ks[0]); b0 = _bbox(m0)
    cell = float(np.clip(0.15 * (b0[2] - b0[0]), 36 * S, 55 * S))   # 色斑 20-60px（原片 f45 实测），人物很大时略放大
    nA, nB, nC = noise(cell), noise(cell * 0.7), noise(cell * 0.6)
    wx, wy = noise(cell * 2.5) - 0.5, noise(cell * 2.5) - 0.5
    cyan, white, purple, pink, fringe = [np.array(c, np.float32) / 255 for c in
                                         ((70, 220, 210), (245, 250, 252), (140, 70, 200), (220, 140, 225), (215, 240, 130))]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def sstep(x, a, b): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)

    def tex(j):
        """液体纹理：青↔白的底，上面漂紫、粉色斑，紫斑边缘一圈黄绿薄膜彩边；坐标先被低频噪声扭曲（像流动的油膜），每帧往下流 8px。"""
        o = flow * j
        mx = xx + wx[o // 2:o // 2 + h, :w] * cell * 0.9
        my = yy + o + wy[o // 2:o // 2 + h, :w] * cell * 1.5
        A = cv2.remap(nA, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        B = cv2.remap(nB, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        C = cv2.remap(nC, mx * 0.97, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        cw = sstep(A, 0.45, 0.8)[..., None]
        out = cyan * (1 - cw) + white * cw
        pm = (sstep(B, 0.6, 0.8) * 0.9)[..., None]
        out = out * (1 - pm) + purple * pm
        fr = (np.clip(sstep(B, 0.52, 0.6) - sstep(B, 0.6, 0.68), 0, 1) * 0.7)[..., None]
        out = out * (1 - fr) + fringe * fr
        pk = (sstep(C, 0.76, 0.86) * 0.7)[..., None]
        out = out * (1 - pk) + pink * pk
        hot = sstep(C, 0.2, 0.08)[..., None] * 0.9          # 白色亮斑（原片 f45 亮处接近纯白）
        return out * (1 - hot) + white * hot

    def soft(m):
        """腐蚀 + 模糊成一团人形，丢掉小于 2% 的碎块（原片没有悬空的小色条）。"""
        mb = (m > 0.5).astype(np.uint8)
        num, lab, st, _ = cv2.connectedComponentsWithStats(mb, 8)
        if num > 2:
            keep = [i for i in range(1, num) if st[i, cv2.CC_STAT_AREA] >= 0.02 * mb.sum()]
            mb = np.isin(lab, keep).astype(np.uint8)
        e = max(3, int(5 * S) | 1)
        mb = cv2.erode(mb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e, e)))
        return np.clip(cv2.GaussianBlur(mb.astype(np.float32), (0, 0), 6 * S) * 1.6, 0, 1), mb

    def shift(a, dx): return cv2.warpAffine(a, _aff(0, 0, dx=dx), (w, h), flags=cv2.INTER_LINEAR)

    def screen(f, rgb, a):
        return 1 - (1 - f) * (1 - rgb * a[..., None])

    def over(f, rgb, a):
        return f * (1 - a[..., None]) + rgb * a[..., None]

    glow_c = np.array((200, 250, 250), np.float32) / 255
    pillar_c = np.array((215, 255, 225), np.float32) / 255
    edge_c = np.array((235, 250, 175), np.float32) / 255
    for j, k in enumerate(ks):
        m = ctx.mask('subject', k)
        if m is None or m.mean() < 0.002: continue
        orig = ctx.frames[k]
        f = orig.astype(np.float32) / 255
        sm, mb = soft(m)
        bb = _bbox(m)
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        cx = (bb[0] + bb[2]) / 2
        base = max(0.2 * w, 1.15 * bw)
        offs = {d: abs(float(np.clip(cx + d * base, 0.3 * bw, w - 0.3 * bw)) - cx) for d in (-1, 1)}
        T = cv2.GaussianBlur(tex(j), (0, 0), 5 * S) * 0.92 + 0.08           # 色斑交界柔化（8-12px 过渡）、略偏粉彩
        if j in (5, 6):                                                   # f38-f39 刚从光柱成形：更白、更糊
            wm = {5: 0.5, 6: 0.22}[j]
            T = T * (1 - wm) + wm
            sm = cv2.GaussianBlur(sm, (0, 0), (6 if j == 5 else 3) * S)
        if j < 5:
            # 光柱：分身位置上一根竖向模糊亮柱，逐帧变亮、慢慢长出人形
            sc_ = [0.6, 0.75, 0.85, 0.95, 1.0][j]
            col = np.zeros((h, w), np.float32)
            col[int(bb[1] + 0.1 * bh):int(bb[3]), int(cx - 0.3 * bw):int(cx + 0.3 * bw)] = 1
            col = cv2.GaussianBlur(col, (0, 0), 20 * S)
            col = col / max(1e-3, col.max())
            shape = col * (1 - [0, 0, .2, .4, .6][j]) + cv2.GaussianBlur(sm, (0, 0), 8 * S) * [0, 0, .2, .4, .6][j]
            al = [0.3, 0.42, 0.5, 0.6, 0.7][j]
            for d in ((1,) if j == 0 else (1, -1)):
                a_ = al * (0.5 if (j == 1 and d < 0) else 1.0)
                f = screen(f, pillar_c[None, None], np.clip(shift(shape, d * offs[d] * sc_) * a_, 0, 1))
        elif j < 21:
            app = {18: 0.75, 19: 0.45, 20: 0.18}.get(j, 1.0)    # f51-f53 向内靠拢
            for d in (-1, 1):
                a_ = shift(sm, d * offs[d] * app)
                f = screen(f, glow_c[None, None], np.clip(cv2.GaussianBlur(a_, (0, 0), 12 * S) * 0.8, 0, 1))
                f = over(f, T, a_ * 0.55)                                 # 半透明发光液体：芯部只盖一半，再用滤色提亮，透出后面的景
                f = screen(f, T, a_ * 0.5)
                # 轮廓一圈黄绿白的薄膜亮边（原片 f40-f50 分身边缘发光）
                edge = np.clip(a_ * (1 - a_) * 4, 0, 1)
                f = screen(f, edge_c[None, None], cv2.GaussianBlur(edge, (0, 0), 2 * S) * 0.7)
        elif j == 21:
            # 合体：本体四周一圈 22px 柔和镭射光晕 + 两腿之间的彩色竖向拖影
            dk = max(3, int(44 * S) | 1)
            mf = mb.astype(np.float32)               # 两个分身刚收进来、还各露出一点：光晕左右不对称
            mf = np.maximum(mf, np.maximum(shift(mf, -offs[-1] * 0.08), shift(mf, offs[1] * 0.06)))
            ring = cv2.dilate((mf > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dk, dk))).astype(np.float32)
            ring = np.clip(cv2.GaussianBlur(ring, (0, 0), 10 * S) * 1.1, 0, 1)
            trail = np.zeros((h, w), np.float32)
            trail[int(bb[1] + 0.55 * bh):int(bb[3]), int(cx - 0.2 * bw):int(cx + 0.2 * bw)] = 0.5
            trail = cv2.GaussianBlur(trail, (0, 0), 4 * S)
            f = screen(f, glow_c[None, None], np.clip(cv2.GaussianBlur(ring, (0, 0), 10 * S) * 0.6, 0, 1))
            f = over(f, T, np.maximum(ring, trail))
        else:
            # 光晕转成更亮的白边
            dk = max(3, int(10 * S) | 1)
            ring = cv2.dilate(mb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dk, dk))).astype(np.float32)
            ring = np.clip(cv2.GaussianBlur(ring, (0, 0), 3 * S) * 1.1, 0, 1)
            f = screen(f, np.ones(3, np.float32)[None, None], np.clip(ring * 0.85 + cv2.GaussianBlur(ring, (0, 0), 12 * S) * 0.45, 0, 1))
        # 本体始终在最上面（分身、光晕都在它后面）
        mm = cv2.GaussianBlur(m, (0, 0), 0.8 * S)[..., None]
        f = f * (1 - mm) + orig.astype(np.float32) / 255 * mm
        ctx.frames[k] = (f * 255).clip(0, 255).astype(np.uint8)
    return True


def clone_trail(ctx, k0, p):
    """C5 克隆拖尾（旷野 3.3 秒）：主体复制约 9 份，一份比一份大 1.12 倍，依次朝画面一角（默认右上）喷出、冲向镜头，
    持续到镜头位结束（原片冲到最大时切），先慢后快。
    复制的是一个完整的物体（原片是红色叉牌）：主体蒙版没过抠图质检时（挑主体的规则把牌子、灯这类当背景，常退到画边一块杂物），
    就在这一帧里自己找最显眼的完整物体抠出来复制；都不合格就不做。"""
    k_last = ctx.n - 1
    q = dict(C5_QC, **{k: p[k] for k in C5_QC if k in p})
    why = subject_issue(ctx, k0, **q)
    m0 = ctx.mask('subject', k0) if why is None else _clone_object(ctx, k0, q)
    if m0 is None: return f'主体{why}，画面里也没找到完整的物体'
    src = ctx.frames[k0].copy()
    c = _centroid(m0)
    corner = {'tr': (ctx.w * 1.05, -ctx.h * 0.05), 'tl': (-ctx.w * 0.05, -ctx.h * 0.05), 'br': (ctx.w * 1.05, ctx.h * 1.05)}[p.get('corner', 'tr')]
    N = int(p.get('copies', 9)); span = max(2, k_last - k0)
    for k in range(k0, ctx.n):
        lin = (k - k0) / span; prog = ease_in(lin)
        f = ctx.frames[k]
        alive = int(1 + min(1.0, lin * 1.4) * (N - 1))
        for i in range(alive, 0, -1):
            s = 1.12 ** i * (1 + prog * 0.8)
            mv = i / N * (0.45 + 0.9 * prog)
            A = _aff(c[0], c[1], s, dx=(corner[0] - c[0]) * mv, dy=(corner[1] - c[1]) * mv)
            f = _paste(f, src, m0, A, 1.0)
        ctx.frames[k] = f
    return True


# C5 复制的物体：每份要放大到 1.12^9 ≈ 2.8 倍再冲向镜头，太大的一出来就糊满画面
C5_QC = dict(min_area=0.01, max_area=0.35)
# 自己找物体时不考虑的：建筑、树、天空里的东西这类背景，和人身上的局部
C5_SKIP = {'building', 'window', 'door', 'tree', 'tree trunk', 'bridge', 'tower', 'plant', 'leaf', 'sun', 'moon', 'pillar',
           'round table', 'bench', 'face', 'hand', 'foot'}


def _clone_object(ctx, k, q):
    """第 k 帧里最显眼的完整物体（开放词表检测，按 置信度^0.5 × 面积^0.5 排），逐个抠轮廓，返回第一个过质检的蒙版（0-1）。"""
    import layers, perceive
    f = ctx.frames[k]
    det = layers.detect_frames([f], list(perceive.VOCAB), conf=0.15)
    if not det: return None
    objs = [o for o in det[0] if o['label'] not in C5_SKIP and q['min_area'] <= (o['box'][2] - o['box'][0]) * (o['box'][3] - o['box'][1]) <= 0.6]
    objs.sort(key=lambda o: -(o['conf'] ** 0.5) * ((o['box'][2] - o['box'][0]) * (o['box'][3] - o['box'][1])) ** 0.5)
    for o in objs[:3]:
        m = layers.segment_frames([f], o['box'])
        if m is None: continue
        m = m[0].astype(np.float32) / 255
        if mask_issue(m, q) is None: return cv2.GaussianBlur(m, (0, 0), 0.8)
    return None


def shatter(ctx, k0, p):
    """C6 碎裂掉落（甜啦啦 1.3-2.1 秒，原片 f39-f63，k0 = f39）。
    碎的单位跟着物体走：物体由天然分开的几瓣组成（花瓣、叶片、拼起来的几块）就只碎其中一瓣，像原片三叶草碎一片；
    一整块实心的（方块、杯子、球、瓶子）整个一起碎。判断见 _shatter_lobes。
    碎要有动机：素材里有手或身体撞上这个物体（_shatter_impact 找到打击帧），就从撞击那一帧起按原片时间线碎，
    裂缝从撞击点出发、V 形缝在撞击那头张开，碎块朝远离撞击的方向飞走；找不到打击动作就按原片节奏在卡点上碎、往下掉。
    时间线（j = 距起碎帧的帧数，原片实测）：j0-1 只错位露出细裂缝（右半 (5,3)/(3,5)px）；j2 闪冷白一帧；j3 恢复；
    j4 起各块以主裂缝远端为铰链张开（±9°→±13°，ease-out 6 帧），j10-13 一起下沉约 10px；j14 起加速飞出
    （位移 0.033H·t + 0.0153H·t²，f54-f58 实测 70/170/340/550/780px），边飞边提亮 30%、加转到约 ±35°。
    块数：小件（不到画面 6%）沿一条直缝劈两半，同原片；大件再从撞击点各放射一条直缝，共 4 块。碎块带 7px 厚边和裂口亮线。
    原位留纯黑空洞，锯齿边（原片就是这样，也是这个特效最有记忆点的地方）；hole='fill' 时改成露出物体背后的画面
    （同镜头其他帧里露出来的背景，剩下的用周围像素扩散补）。"""
    S = _S(ctx); h, w = ctx.h, ctx.w
    name = p.get('mask', 'shatter')
    obj = _shatter_piece(ctx, k0, p)
    if obj is None: return False
    mb, name = obj
    is_subj = name == 'subject'
    hit = None if is_subj else _shatter_impact(ctx, name, k0, p)
    if hit is not None:
        k0 = hit[0]
        obj = _shatter_piece(ctx, k0, dict(p, mask=name))
        if obj is None: return False
        mb = obj[0]
    lobes = [mb] if is_subj else _shatter_lobes(mb, S)
    c = _centroid(mb)
    if hit is not None:
        P = np.array(hit[1], np.float32)
        part = min(lobes, key=lambda m: _dist_to(m, P))
    else:
        # 没有打击：碎最突出的那一瓣（离整体质心最远，偏上优先；原片碎的是右上那片花瓣）
        part = max(lobes, key=lambda m: math.hypot(_centroid(m)[0] - c[0], _centroid(m)[1] - c[1]) + 0.5 * (c[1] - _centroid(m)[1]))
    part = part.astype(np.uint8)
    pc = _centroid(part)
    rng = np.random.default_rng(p.get('seed', 6))
    if hit is not None:
        u = np.array(hit[2], np.float32)
        P = _shatter_entry(part, P, u)
    else:
        a = math.radians(p.get('crack_angle', 10))
        u = np.array((math.sin(a), -math.cos(a)), np.float32)   # 上端往右偏 10°
        P = _shatter_entry(part, np.array(pc, np.float32) - u * 4 * h, u)
    src = ctx.frames[k0].copy()
    subj = [None] * ctx.n
    if not is_subj:
        for k in range(k0, ctx.n): subj[k] = _occluder(ctx, name, k)
    # 运镜 + 手持晃动：第 k0 帧到第 k 帧的整体变换，碎片、洞、背景都跟着它走
    excl = cv2.dilate(mb, np.ones((int(22 * S) | 1,) * 2, np.uint8)) > 0
    if subj[k0] is not None: excl |= subj[k0] > 0.3
    Ms = _shatter_motion(ctx, k0, excl)
    # 原位的背景
    hole0 = (cv2.dilate(part, np.ones((int(14 * S) | 1,) * 2, np.uint8)) > 0) & ~((mb > 0) & (part == 0))   # 只碎一瓣时不咬到旁边几瓣
    occ_k0 = cv2.erode((subj[k0] > 0.3).astype(np.uint8), np.ones((int(6 * S) | 1,) * 2, np.uint8)) > 0 if subj[k0] is not None else np.zeros_like(hole0)
    black = p.get('hole', 'black') == 'black' and not is_subj     # 原片：碎片原位留纯黑空洞（锯齿边），随推镜放大；hole='fill' 才补背景
    if black:
        jag = cv2.dilate(part, np.ones((int(20 * S) | 1,) * 2, np.uint8)).astype(np.float32)
        noise = cv2.resize(rng.random((max(2, h // int(12 * S)), max(2, w // int(12 * S)))).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        hole0 = ((jag > 0) & ((cv2.dilate(part, np.ones((int(8 * S) | 1,) * 2, np.uint8)) > 0) | (noise > 0.5))) & ~((mb > 0) & (part == 0))
        plate = np.zeros_like(ctx.frames[k0])
    else:
        plate = _shatter_plate(ctx, k0, hole0 & ~occ_k0, Ms, name, is_subj, excl)
    pieces, hinge, cracks = _shatter_cut(part, P, u, S, rng, p.get('pieces'))
    # 裂缝细线（j0-1、j3 画在碎片上）
    src_cr = src.copy()
    crack_m = cv2.GaussianBlur((cracks * part).astype(np.float32), (0, 0), 0.6 * S)
    src_cr = _mix(src_cr, np.array((18, 16, 16), np.float32), np.clip(crack_m * 0.9, 0, 1)[..., None])
    bright = (src.astype(np.float32) * 1.3).clip(0, 255).astype(np.uint8)
    lum = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY).astype(np.float32)[..., None] / 255
    flash = _mix(src, np.array((150, 170, 200), np.float32) + lum * np.array((85, 75, 55), np.float32), 0.8)   # 中间调落在 (195,210,230)
    glow = cv2.GaussianBlur(part.astype(np.float32), (0, 0), 10 * S) * (1 - part)
    white = np.full_like(src, 235)
    dark = np.full_like(src, 16)
    # 厚边：碎片下方错开 7px 的暗面（取碎片自身平均色的 45%）；裂口亮线：沿裂缝 2px 的提亮边
    tvec = np.array((0.35, 1.0)) / math.hypot(0.35, 1.0) * 7 * S
    for pc_ in pieces:
        m = pc_['m'] > 0
        pc_['side'] = np.zeros_like(src); pc_['side'][:] = (src[m].astype(np.float32).mean(0) * 0.45).astype(np.uint8)
        pc_['rim'] = np.clip(cv2.GaussianBlur((pc_['m'] * cv2.dilate(cracks, np.ones((int(2.5 * S) | 1,) * 2, np.uint8))).astype(np.float32), (0, 0), 0.8 * S) * 1.2, 0, 1)
    rimcol = _mix(src, np.array((255, 252, 240), np.float32), 0.7)
    # 飞出方向与速度：有打击时朝远离撞击的方向（主方向 u，左右两半各往外偏），否则往下掉
    H_ = 1440 * S
    for pc_ in pieces:
        d, outer = pc_['d'], pc_['outer']
        n = np.array((-u[1], u[0]))
        dv = np.array((0.12 * d * n[0], 1.0))                          # 张开按撞击方向，坠落一律受重力往下掉（原片两片往下掉、各转约 ±35°）
        dv = dv / (np.linalg.norm(dv) + 1e-6)
        pc_['dir'] = dv
        ys, xs = np.nonzero(pc_['m'][::4, ::4]); pts = np.stack([xs * 4, ys * 4], 1).astype(np.float32)
        tx = np.where(dv[0] > 1e-3, (w + 0.05 * w - pts[:, 0]) / max(dv[0], 1e-3), np.where(dv[0] < -1e-3, (pts[:, 0] + 0.05 * w) / max(-dv[0], 1e-3), 1e9))
        ty = np.where(dv[1] > 1e-3, (h + 0.05 * h - pts[:, 1]) / max(dv[1], 1e-3), np.where(dv[1] < -1e-3, (pts[:, 1] + 0.05 * h) / max(-dv[1], 1e-3), 1e9))
        need = float(np.minimum(tx, ty).max()) if len(pts) else h
        pc_['gain'] = float(np.clip(need / (0.95 * H_), 0.6, 3.0))   # 按离画面边的距离缩放速度，保证和原片一样在起碎后约 21 帧全部出画
    for j, k in enumerate(range(k0, ctx.n)):
        M = Ms[k]
        M2 = M[:2].astype(np.float32)
        f = ctx.frames[k]
        if j == 2:
            f = _paste(f, white, np.clip(cv2.warpAffine(glow, M2, (w, h)), 0, 1))
            for pc_ in pieces:
                f = _paste(f, flash, pc_['m'].astype(np.float32), M2)
            ctx.frames[k] = _keep_subject(f, ctx.frames[k], subj[k]); continue
        hole = cv2.warpAffine(hole0.astype(np.float32), M2, (w, h), flags=cv2.INTER_LINEAR)
        if is_subj:
            sm = ctx.mask('subject', k)
            if sm is not None: hole = np.maximum(hole, cv2.dilate((sm > 0.3).astype(np.float32), np.ones((int(8 * S) | 1,) * 2, np.uint8)))
        if subj[k] is not None: hole = hole * (1 - cv2.erode(np.clip(subj[k], 0, 1), np.ones((int(6 * S) | 1,) * 2, np.uint8)))   # 人在物体前面，补的背景不盖住人（蒙版边缘往里收 3px，免得留下物体的边）
        if j < 4:
            f = _paste(f, dark, cv2.warpAffine(part.astype(np.float32), M2, (w, h)))     # 错位露出的细缝是暗的
        else:
            bg = cv2.warpAffine(plate, M2, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            f = _paste(f, bg, np.clip(cv2.GaussianBlur(hole, (0, 0), (0.5 if black else 1.5) * S), 0, 1))
        live = []
        for pc_ in pieces:
            d, outer = pc_['d'], pc_['outer']
            fall = j - 14 + (1 if outer else 0)            # 外侧小块早一帧飞
            if j < 4:
                off = [(5, 3), (3, 5), (0, 0), (3, 5)][j]
                A = _aff(0, 0, dx=off[0] * S, dy=off[1] * S) if d > 0 else _aff(0, 0)
                if outer: A = _aff(0, 0, dx=A[0, 2] + d * 2 * S, dy=A[1, 2] + 2 * S)
            else:
                th = (9 + 4 * ease_out((j - 4) / 6)) * (1.35 if outer else 1.0)
                sink = 10 * S * ease_out((j - 10) / 3) if j >= 10 else 0.0
                push = 0.012 * H_ * ease_out((j - 4) / 6) if hit is not None else 0.0
                dist = pc_['gain'] * H_ * (0.033 * fall + 0.0153 * fall * fall) if fall > 0 else 0.0
                mv = pc_['dir'] * dist + (u * push if hit is not None else 0)
                rot = -d * (th + max(0, fall) * 6 * (1.4 if outer else 1.0))
                A = _aff(hinge[0], hinge[1], 1.0, rot=rot, dx=float(mv[0]), dy=float(mv[1]) + (sink if hit is None else 0))
            A = (M @ np.vstack([A, [0, 0, 1]]))[:2].astype(np.float32)
            live.append((pc_, A, fall))
        if j >= 4:
            # 碎片落在背景上的软影子，飞远后消失
            sh = np.zeros((h, w), np.float32)
            for pc_, A, fall in live:
                if fall < 4: sh = np.maximum(sh, cv2.warpAffine(pc_['m'].astype(np.float32), A, (w, h)) * (1 - max(0, fall) / 4))
            sh = cv2.GaussianBlur(cv2.warpAffine(sh, _aff(0, 0, dx=8 * S, dy=14 * S), (w, h)), (0, 0), 14 * S) * 0.45
            f = _paste(f, dark, np.clip(sh * hole, 0, 1))
        for pc_, A, fall in live:
            mf = pc_['m'].astype(np.float32)
            img = bright if fall >= 1 else (src_cr if j < 4 else src)
            if j >= 4:
                At = A.copy(); At[:, 2] += tvec.astype(np.float32)
                f = _paste(f, pc_['side'], mf, At)
            f = _paste(f, img, mf, A)
            if j >= 4: f = _paste(f, rimcol, pc_['rim'] * 0.6, A)
        ctx.frames[k] = _keep_subject(f, ctx.frames[k], subj[k]) if j < 4 else f
    return True


def _occluder(ctx, name, k):
    """第 k 帧挡在要碎的物体前面的人（拳头、手）：主体蒙版。主体挑到的就是这个物体本身时（画面里没有人，主体退到最显眼的物体，
    常常正是要碎的招牌、钟）它不是遮挡物，返回 None；否则碎片飞走后原物体会被当成「人」原样放回，原位不留洞、和碎片叠成重影。"""
    sm = ctx.mask('subject', k)
    if sm is None: return None
    sb = sm > 0.5
    if not sb.any(): return None
    mo = ctx.mask(name, k)
    if mo is not None and (sb & (mo > 0.5)).sum() > 0.5 * sb.sum(): return None
    return sm


def _keep_subject(f, orig, sm):
    """碎裂前几帧人还在物体前面（拳头压在方块上）：把主体原像素放回最上面。"""
    if sm is None: return f
    m = np.clip(sm, 0, 1)[..., None]
    return (f.astype(np.float32) * (1 - m) + orig.astype(np.float32) * m).astype(np.uint8)


def _dist_to(m, P):
    ys, xs = np.nonzero(m)
    return float(np.min(np.hypot(xs - P[0], ys - P[1]))) if len(xs) else 1e9


# C6 能碎的东西：只碎非人物体（原片碎的是三叶草气球的一片；问号砖这类方块装置常被检测成 box / toy / traffic light / clock）。
# 人和动物一律不碎：找不到这些物体就不画。渲染器给挂了 C6 的镜头位按这张词表登记 'shatter' 蒙版。
SHATTER_LABELS = ['box', 'balloon', 'poster', 'billboard', 'shop sign', 'neon sign', 'street sign', 'flower', 'plush toy', 'toy', 'statue',
                  'clock', 'traffic light', 'umbrella', 'screen', 'cup', 'bottle', 'vase', 'ball']


def _shatter_piece(ctx, k0, p):
    """要碎的物体（第 k0 帧的 0/1 蒙版, 蒙版名）：p.mask（默认 'shatter'，按 SHATTER_LABELS 抠的非人物体），整个物体。
    取最大连通块，再并上被遮挡切开的同一物体碎块（面积 ≥ 最大块 15%、外框挨着最大块）。"""
    for name in (p.get('mask', 'shatter'),):
        m = ctx.mask(name, k0)
        if m is None: continue
        n, lab, st, _ = cv2.connectedComponentsWithStats((m > 0.5).astype(np.uint8), 8)
        if n <= 1: continue
        ib = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); big = st[ib, cv2.CC_STAT_AREA]
        bx0, by0, bw, bh = st[ib, :4]; mg = 0.05 * max(bw, bh)
        keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.15 * big                # 外框挨着最大块的才算同一个物体
                and st[i, 0] < bx0 + bw + mg and st[i, 0] + st[i, 2] > bx0 - mg and st[i, 1] < by0 + bh + mg and st[i, 1] + st[i, 3] > by0 - mg]
        mb = np.isin(lab, keep).astype(np.uint8)
        if mb.mean() >= 0.01: return mb, name
    return None


def _shatter_lobes(mb, S):
    """物体由几瓣组成：距离变换在每一瓣中心各有一个峰，瓣和瓣之间是窄颈（三叶草、花、拼接件）；实心件（方块、杯子、球、瓶子）
    只有一个峰或一条连续的脊。取距离 > 0.5 倍最大值的区域，分成 ≥2 个都够大的连通块、且整体凸度 < 0.88 才算多瓣，
    按分水岭把每个像素分给最近的峰；否则返回整个物体。"""
    dist = cv2.distanceTransform(mb, cv2.DIST_L2, 5)
    dm = dist.max()
    if dm < 6 * S: return [mb]
    n, lab, st, _ = cv2.connectedComponentsWithStats((dist > 0.5 * dm).astype(np.uint8), 8)
    seeds = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.15 * st[1:, cv2.CC_STAT_AREA].max()]
    cnt, _ = cv2.findContours(mb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.contourArea(cv2.convexHull(np.vstack(cnt)))
    solidity = mb.sum() / max(hull, 1)
    if len(seeds) < 2 or solidity >= 0.88: return [mb]
    # 每个峰在物体内部同步往外长（1/4 小图上逐圈膨胀），先长到的峰拿走这个像素：等于按物体内的测地距离分给最近的峰
    hh, ww = mb.shape
    sz = (max(8, ww // 4), max(8, hh // 4))
    ms = cv2.resize(mb, sz, interpolation=cv2.INTER_NEAREST) > 0
    lab_s = cv2.resize(lab.astype(np.float32), sz, interpolation=cv2.INTER_NEAREST).astype(np.int32)
    mk = np.zeros(ms.shape, np.int32)
    for i, s_ in enumerate(seeds): mk[(lab_s == s_) & ms] = i + 1
    k3 = np.ones((3, 3), np.uint8)
    for _ in range(sum(sz)):
        free = ms & (mk == 0)
        if not free.any(): break
        grown = False
        for i in range(len(seeds)):
            add = (cv2.dilate((mk == i + 1).astype(np.uint8), k3) > 0) & free
            if add.any(): mk[add] = i + 1; free &= ~add; grown = True
        if not grown: break
    mk = cv2.resize(mk.astype(np.float32), (ww, hh), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    lobes = [((mk == i + 1) & (mb > 0)).astype(np.uint8) for i in range(len(seeds))]
    lobes = [l for l in lobes if l.sum() >= 0.1 * mb.sum()]
    return lobes if len(lobes) >= 2 else [mb]


def _shatter_impact(ctx, name, k_def, p):
    """素材里真实的打击时刻：主体靠近物体那一圈（物体外 10% 画宽内）的像素朝物体方向的光流速度，
    出现一段明显的冲刺（峰值 ≥ 0.6% 画宽/帧）后掉到峰值 40% 以下，掉下来那一帧主体又贴着物体（≤ 2% 画宽），就是撞上的帧。
    多次打击时取离模板起碎帧最近、且后面还剩 ≥ 20 帧能演完的那次。返回 (帧号, 撞击点, 撞击方向单位向量) 或 None。"""
    if p.get('impact') is False: return None
    n = ctx.n
    sc = min(1.0, 360 / ctx.w)
    sw, sh = int(ctx.w * sc), int(ctx.h * sc)
    gray = [cv2.cvtColor(cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY) for f in ctx.frames]
    v = np.zeros(n); info = [None] * n
    for k in range(1, n):
        mo, ms = ctx.mask(name, k - 1), _occluder(ctx, name, k - 1)
        if mo is None or ms is None: return None
        mo = cv2.resize(mo, (sw, sh)) > 0.5; ms = cv2.resize(ms, (sw, sh)) > 0.5
        if not mo.any() or not ms.any(): continue
        dt = cv2.distanceTransform((~mo).astype(np.uint8), cv2.DIST_L2, 5)
        gx = cv2.Sobel(dt, cv2.CV_32F, 1, 0, ksize=5); gy = cv2.Sobel(dt, cv2.CV_32F, 0, 1, ksize=5); gn = np.hypot(gx, gy) + 1e-6
        near = ms & ~mo & (dt < 0.1 * sw)
        if near.sum() < 20: continue
        fl = cv2.calcOpticalFlowFarneback(gray[k - 1], gray[k], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        ap = -(fl[..., 0] * gx + fl[..., 1] * gy) / gn
        v[k] = np.percentile(ap[near], 95) / sw
        fast = near & (ap >= 0.5 * v[k] * sw) & (ap > 0)
        if fast.sum() >= 5:
            ys, xs = np.nonzero(fast)
            info[k] = (xs.mean() / sc, ys.mean() / sc, float(np.median(fl[..., 0][fast])), float(np.median(fl[..., 1][fast])))
    hits = []
    k = 1
    while k < n:
        if v[k] < 0.006: k += 1; continue
        k1 = k
        while k1 + 1 < n and v[k1 + 1] >= 0.4 * v[k:k1 + 1].max(): k1 += 1
        peak = v[k:k1 + 1].max()
        ks = [i for i in range(k, k1 + 1) if info[i] is not None]
        kh = k1                                               # 冲刺最后一帧 = 撞上
        mo, ms = ctx.mask(name, kh), _occluder(ctx, name, kh)
        if ks and mo is not None and ms is not None and k1 + 1 < n:
            dt = cv2.distanceTransform((mo < 0.5).astype(np.uint8), cv2.DIST_L2, 5)
            sub = (ms > 0.5) & (mo < 0.5)
            if sub.any() and dt[sub].min() <= 0.02 * ctx.w:
                x = np.mean([info[i][0] for i in ks]); y = np.mean([info[i][1] for i in ks])
                fx_ = np.mean([info[i][2] for i in ks]); fy_ = np.mean([info[i][3] for i in ks])
                ln = math.hypot(fx_, fy_)
                if ln > 1e-3:
                    # 撞击点：冲刺区域质心沿运动方向最先碰到的物体像素（找不到就取最近的物体像素）
                    ys, xs = np.nonzero(mo > 0.5)
                    rel = np.stack([xs - x, ys - y], 1)
                    along = rel @ np.array((fx_ / ln, fy_ / ln)); perp = np.abs(rel @ np.array((-fy_ / ln, fx_ / ln)))
                    ok = (along > 0) & (perp < 0.04 * ctx.w)
                    i = np.argmin(np.where(ok, along, 1e9)) if ok.any() else np.argmin(np.hypot(rel[:, 0], rel[:, 1]))
                    hits.append((kh, (float(xs[i]), float(ys[i])), (fx_ / ln, fy_ / ln), peak))
        k = k1 + 1
    hits = [hh for hh in hits if n - hh[0] >= 20]
    if not hits: return None
    return min(hits, key=lambda hh: abs(hh[0] - k_def))[:3]


def _shatter_entry(part, P, u):
    """从 P 沿 u 方向射进去，第一次碰到碎块的点（裂缝起点）。"""
    h, w = part.shape
    for t in range(0, 4 * max(h, w), 2):
        x, y = int(P[0] + u[0] * t), int(P[1] + u[1] * t)
        if 0 <= x < w and 0 <= y < h and part[y, x]: return np.array((x, y), np.float32)
    ys, xs = np.nonzero(part)
    i = np.argmin(np.hypot(xs - P[0], ys - P[1]))
    return np.array((xs[i], ys[i]), np.float32)


def _shatter_cut(part, P, u, S, rng, npieces=None):
    """裂法：主裂缝从 P 沿 u 贯穿整块，远端是铰链（原片「一条竖直偏右 10° 的直缝、以缝顶为铰链张开」）；
    特别大的物体（≥ 画面 25%）再从主缝起点附近各往两侧放射一条直缝（偏离主缝约 30°/38°），切成 4 块；一般物体劈两半，像原片「劈开一条缝」。
    返回 (碎块列表 [{m, d=-1 左/+1 右, outer}], 铰链点, 裂缝线蒙版)。"""
    h, w = part.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    n = np.array((-u[1], u[0]), np.float32)                   # 主缝右侧法向
    rx, ry = xx - P[0], yy - P[1]
    along = rx * u[0] + ry * u[1]
    jit = np.interp(along, np.linspace(-2 * h, 2 * h, 90), rng.normal(0, 1.5 * S, 90))   # 直缝，只带约 60px 一段的轻微起伏
    side = rx * n[0] + ry * n[1] + jit
    band = (np.abs(side) < 3 * S) & (part > 0)
    L = float(along[band].max()) if band.any() else float(along[part > 0].max())
    hinge = (float(P[0] + u[0] * L), float(P[1] + u[1] * L))
    cr = np.abs(side) < 1.0 * S
    if npieces is None: npieces = 4 if part.mean() >= 0.25 else 2
    pcs = []
    Q = np.array(P) + u * 0.12 * L
    for d in (-1, 1):
        half = (part > 0) & ((side < 0) if d < 0 else (side >= 0))
        if npieces < 4:
            pcs.append(dict(m=half.astype(np.uint8), d=d, outer=False)); continue
        ang = math.radians(38 if d < 0 else 30)
        v = u * math.cos(ang) + n * d * math.sin(ang)             # 放射缝方向
        nv = np.array((-v[1], v[0]), np.float32)
        qx, qy = xx - Q[0], yy - Q[1]
        a2 = qx * v[0] + qy * v[1]
        s2 = (qx * nv[0] + qy * nv[1]) * d + np.interp(a2, np.linspace(-2 * h, 2 * h, 90), rng.normal(0, 1.5 * S, 90))
        outer = half & (s2 > 0)                                   # 放射缝外侧（离主缝更远的那块）
        if outer.sum() < 0.08 * half.sum() or (half & ~outer).sum() < 0.08 * half.sum():
            pcs.append(dict(m=half.astype(np.uint8), d=d, outer=False)); continue
        cr |= (np.abs(s2) < 1.0 * S) & half & (a2 > 0)
        pcs.append(dict(m=(half & ~outer).astype(np.uint8), d=d, outer=False))
        pcs.append(dict(m=outer.astype(np.uint8), d=d, outer=True))
    return pcs, hinge, cr.astype(np.uint8)


def _shatter_motion(ctx, k0, excl):
    """第 k0 帧 → 每一帧的整体变换（3×3）：在物体和人以外的背景上取角点做光流，拟合相似变换（运镜推拉 + 手持晃动都算进去）；
    点不够时退到渲染给的运镜矩阵。"""
    n = ctx.n
    eye = [np.eye(3) for _ in range(n)]
    inv0 = None
    if ctx.mats is not None:
        inv0 = np.linalg.inv(np.vstack([ctx.mats[min(k0, len(ctx.mats) - 1)], [0, 0, 1]]))
    def by_mats(k):
        return np.vstack([ctx.mats[min(k, len(ctx.mats) - 1)], [0, 0, 1]]) @ inv0 if inv0 is not None else np.eye(3)
    sc = min(1.0, 540 / ctx.w)
    sz = (int(ctx.w * sc), int(ctx.h * sc))
    g0 = cv2.cvtColor(cv2.resize(ctx.frames[k0], sz, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    msk = (cv2.resize((~excl).astype(np.uint8), sz, interpolation=cv2.INTER_NEAREST) * 255)
    pts = cv2.goodFeaturesToTrack(g0, 400, 0.01, 8, mask=msk)
    out = eye
    for k in range(n):
        if k == k0: continue
        M = None
        if pts is not None and len(pts) >= 15:
            g = cv2.cvtColor(cv2.resize(ctx.frames[k], sz, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
            p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g, pts, None, winSize=(21, 21), maxLevel=3)
            ok = st[:, 0] == 1
            if ok.sum() >= 12:
                A, inl = cv2.estimateAffinePartial2D(pts[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0)
                if A is not None and inl is not None and inl.sum() >= 10:
                    A = A.astype(np.float64); A[:, 2] /= sc
                    M = np.vstack([A, [0, 0, 1]])
        out[k] = M if M is not None else by_mats(k)
    return out


def _shatter_plate(ctx, k0, hole, Ms, name, is_subj, excl):
    """第 k0 帧去掉物体后的背景：先从同一镜头其他帧里找这块区域没被物体（和人）挡住的像素，对齐后取平均；
    剩下没露出来过的部分用画面里别处的同类纹理补（_shatter_complete，墙面、地砖的走向和花纹能接上），再加回同周围一致的颗粒。"""
    h, w = hole.shape
    S = _S(ctx)
    base = ctx.frames[k0].copy()
    acc = np.zeros((h, w, 3), np.float32); cnt = np.zeros((h, w), np.float32)
    kd = np.ones((int(12 * S) | 1,) * 2, np.uint8)
    for k in range(ctx.n):
        if k == k0: continue
        inv = np.linalg.inv(Ms[k])[:2].astype(np.float32)
        occ = ctx.mask(name, k)
        occ = (occ > 0.3) if occ is not None else np.ones((h, w), bool)
        sm = ctx.mask('subject', k)
        if sm is not None: occ |= sm > 0.3
        occ = cv2.dilate(occ.astype(np.uint8), kd)
        occ = cv2.warpAffine(occ, inv, (w, h), flags=cv2.INTER_NEAREST, borderValue=1) > 0
        av = hole & ~occ
        if av.sum() < 50: continue
        fk = cv2.warpAffine(ctx.frames[k], inv, (w, h), flags=cv2.INTER_LINEAR)
        acc[av] += fk[av]; cnt[av] += 1
    got = cnt > 0
    if got.sum() < 0.15 * hole.sum(): got[:] = False          # 物体基本没动（固定装置）：边上零星露出的几条缝不用，免得拼出轮廓线
    if got.any(): base[got] = (acc[got] / cnt[got][:, None]).astype(np.uint8)
    rest = hole & ~got
    if not rest.any(): return base
    # 物体本身、它旁边一圈、人都当未知：既不拿来当样本，也不让它们的颜色影响匹配
    unk = rest | (excl & ~got)
    if not is_subj:
        sm = ctx.mask('subject', k0)
        if sm is not None: unk = unk | (sm > 0.3)
    res = _shatter_complete(base, unk, ~unk, long_side=360)
    lw, lh = (res[0].shape[1], res[0].shape[0]) if res is not None else (int(w / max(1.0, max(h, w) / 300)), int(h / max(1.0, max(h, w) / 300)))
    un = cv2.dilate((cv2.resize(unk.astype(np.uint8), (lw, lh), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    ns = cv2.inpaint(cv2.resize(base, (lw, lh), interpolation=cv2.INTER_AREA), un * 255, 6, cv2.INPAINT_NS).astype(np.float32)
    if res is not None:
        # 纹理取样本块，大尺度明暗取扩散结果：样本块容易拼出生硬的大色块边，低频换成扩散的过渡更自然
        fl = cv2.GaussianBlur(ns, (0, 0), 6) + res[0] - cv2.GaussianBlur(res[0], (0, 0), 6)
    else:
        fl = cv2.GaussianBlur(ns, (0, 0), 1.5)                  # 样本太少（物体几乎占满画面）：只用扩散
    big = cv2.GaussianBlur(cv2.resize(fl, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), 1.2 * S)   # 抹掉小图放大后的台阶边
    # 颗粒：取洞外一圈已知像素的高频残差强度
    hp = base.astype(np.float32) - cv2.GaussianBlur(base.astype(np.float32), (0, 0), 2)
    ring = (cv2.dilate(hole.astype(np.uint8), np.ones((int(40 * S) | 1,) * 2, np.uint8)) > 0) & ~hole & ~excl
    sd = float(hp[ring].std()) if ring.sum() > 100 else 2.0
    nz = cv2.GaussianBlur(np.random.default_rng(0).normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.7) * 1.6
    big = big + (nz * sd)[..., None]
    a = cv2.GaussianBlur(rest.astype(np.float32), (0, 0), 2.5 * S)[..., None]
    return (base * (1 - a) + big * a).clip(0, 255).astype(np.uint8)



def _shatter_complete(img, hole, src_ok, long_side=300, ps=7, seed=0):
    """补洞（Wexler 式多尺度 PatchMatch 补全）：hole 里的每个 ps×ps 小块都去画面其他地方（src_ok 且整块已知）找最像的一块，
    多块投票合成像素，从小图逐级放大。返回 long_side 尺度下补好的图（float32）和缩放倍数。"""
    rng = np.random.default_rng(seed)
    H, W = hole.shape
    s = max(1.0, max(H, W) / long_side)
    w0, h0 = int(round(W / s)), int(round(H / s))
    r = ps // 2
    levels = []
    lw, lh = w0, h0
    while min(lw, lh) > 40:
        levels.append((lw, lh)); lw, lh = lw // 2, lh // 2
    levels = levels[::-1]
    nnf = None
    offs = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
    for li, (lw, lh) in enumerate(levels):
        im = cv2.resize(img, (lw, lh), interpolation=cv2.INTER_AREA).astype(np.float32)
        hl = cv2.resize(hole.astype(np.uint8), (lw, lh), interpolation=cv2.INTER_AREA) > 0
        ok = cv2.resize(src_ok.astype(np.uint8), (lw, lh), interpolation=cv2.INTER_NEAREST) > 0
        # 样本中心：整块落在可用区里
        sc = cv2.erode((ok & ~hl).astype(np.uint8), np.ones((ps, ps), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        sy, sx = np.nonzero(sc)
        if len(sy) < 10: return None
        # 目标：洞里的像素，以及中心离洞不到 r 的像素（它们的块覆盖到洞）
        tg = cv2.dilate(hl.astype(np.uint8), np.ones((ps, ps), np.uint8)) > 0
        ty, tx = np.nonzero(tg)
        if li == 0:
            im = cv2.inpaint(im.clip(0, 255).astype(np.uint8), hl.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA).astype(np.float32)
            i = rng.integers(0, len(sy), len(ty))
            ny, nx = sy[i], sx[i]
        else:
            # 上一级的对应关系放大两倍
            py, px = np.minimum(ty // 2, nnf.shape[0] - 1), np.minimum(tx // 2, nnf.shape[1] - 1)
            ny = np.clip(nnf[py, px, 0] * 2 + (ty % 2), r, lh - r - 1); nx = np.clip(nnf[py, px, 1] * 2 + (tx % 2), r, lw - r - 1)
            bad = ~sc[ny, nx]
            if bad.any():
                i = rng.integers(0, len(sy), bad.sum()); ny[bad], nx[bad] = sy[i], sx[i]
            im[hl] = up[hl]
        pad = cv2.copyMakeBorder(im, r, r, r, r, cv2.BORDER_REFLECT)
        def cost(cy, cx, cur):
            c = np.zeros(len(ty), np.float32)
            for dy, dx in offs:
                a = cur[ty + dy + r, tx + dx + r]; b = pad[cy + dy + r, cx + dx + r]
                c += ((a - b) ** 2).sum(1)
            return c
        n_em = 3 if li < len(levels) - 1 else 2
        lut = -np.ones((lh, lw), np.int64); lut[ty, tx] = np.arange(len(ty))
        for em in range(n_em):
            cur = pad.copy()
            best = cost(ny, nx, cur)
            for it in range(4):
                # 传播：邻居的对应 + 位移
                for (dy, dx) in ((0, 1), (1, 0), (0, -1), (-1, 0)) if it % 2 == 0 else ((0, -1), (-1, 0), (0, 1), (1, 0)):
                    qy, qx = np.clip(ty - dy, 0, lh - 1), np.clip(tx - dx, 0, lw - 1)
                    j = lut[qy, qx]; v = j >= 0
                    cy, cx = ny.copy(), nx.copy()
                    cy[v] = ny[j[v]] + dy; cx[v] = nx[j[v]] + dx
                    cy = np.clip(cy, r, lh - r - 1); cx = np.clip(cx, r, lw - r - 1)
                    g = v & sc[cy, cx]
                    if not g.any(): continue
                    c = np.full(len(ty), np.inf, np.float32); c[g] = cost(cy, cx, cur)[g]
                    m = c < best; ny[m], nx[m], best[m] = cy[m], cx[m], c[m]
                # 随机搜索：半径逐级减半
                rad = max(lw, lh)
                while rad >= 1:
                    cy = np.clip(ny + rng.integers(-rad, rad + 1, len(ty)), r, lh - r - 1)
                    cx = np.clip(nx + rng.integers(-rad, rad + 1, len(ty)), r, lw - r - 1)
                    g = sc[cy, cx]
                    c = np.full(len(ty), np.inf, np.float32); c[g] = cost(cy, cx, cur)[g]
                    m = c < best; ny[m], nx[m], best[m] = cy[m], cx[m], c[m]
                    rad //= 2
            # 投票：每个洞里像素 = 覆盖它的所有块里对应位置的平均
            acc = np.zeros((lh + 2 * r, lw + 2 * r, 3), np.float32); wt = np.zeros((lh + 2 * r, lw + 2 * r), np.float32)
            sim = np.exp(-best / (np.median(best) + 1e-3) / 2)
            for dy, dx in offs:
                np.add.at(acc, (ty + dy + r, tx + dx + r), pad[ny + dy + r, nx + dx + r] * sim[:, None])
                np.add.at(wt, (ty + dy + r, tx + dx + r), sim)
            new = acc[r:-r, r:-r] / np.maximum(wt[r:-r, r:-r], 1e-6)[..., None]
            im[hl] = new[hl]
            pad = cv2.copyMakeBorder(im, r, r, r, r, cv2.BORDER_REFLECT)
        nnf = np.zeros((lh, lw, 2), np.int64); nnf[ty, tx, 0] = ny; nnf[ty, tx, 1] = nx
        if li < len(levels) - 1:
            nw, nh = levels[li + 1]
            up = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return im, (W / w0, H / h0)

def roll(ctx, k0, p):
    """C8 镜内滚转：mode=roll 慢速加速滚转 0→4.2°（23 帧，放大 1.04 防黑边，moment）；mode=swing 4 帧甩转到 -22° 并放大（富士山下黑胶前蓄势）。"""
    mode = p.get('mode', 'roll')
    n = int(p.get('frames', 23 if mode == 'roll' else 4))
    end = p.get('angle', 4.2 if mode == 'roll' else -22)
    for j, k in enumerate(range(k0, min(k0 + n, ctx.n))):
        t = ease_in((j + 1) / n)
        ang = end * t
        s = 1.04 if mode == 'roll' else 1 + 0.45 * t
        ctx.frames[k] = cv2.warpAffine(ctx.frames[k], _aff(ctx.w / 2, ctx.h / 2, s, rot=ang), (ctx.w, ctx.h), borderMode=cv2.BORDER_REFLECT101)
    if mode == 'roll':
        for k in range(k0 + n, ctx.n):
            ctx.frames[k] = cv2.warpAffine(ctx.frames[k], _aff(ctx.w / 2, ctx.h / 2, 1.04, rot=end), (ctx.w, ctx.h), borderMode=cv2.BORDER_REFLECT101)
    return True


REGISTRY = {'C1': red_hit, 'C2': white_flash, 'C3': holo_clones, 'C5': clone_trail, 'C6': shatter, 'C8': roll}
NAMES = {'C1': '受击红闪', 'C2': '主体闪白', 'C3': '全息分身', 'C5': '克隆拖尾', 'C6': '碎裂掉落', 'C8': '镜内滚转'}
NEEDS_MASK = {'C1', 'C2', 'C3', 'C5', 'C6'}


def slot_effects(s, ps, plan):
    """这个镜头位要做的特效：计划里写的 + 模板原片的（C 类，时间换成相对本镜头位）。"""
    out = list(ps.get('effects') or [])
    if plan.get('template_effects', True) and not ps.get('effects'):
        for e in s.get('effects') or []:
            if e.get('id') in REGISTRY:
                out.append(dict(e, t=max(0.0, e.get('t0', s['t0']) - s['t0'])))
    return out


def apply(ctx, effects, fps):
    """依次执行特效，返回日志用的说明。"""
    notes = []
    for e in effects:
        fn = REGISTRY.get(e.get('id'))
        if fn is None: continue
        k0 = min(ctx.n - 1, int(round(e.get('t', 0) * fps)))
        ok = fn(ctx, k0, e)          # True 做了；False 没抠到主体；字符串 = 跳过的原因
        notes.append(f"{e['id']}{NAMES.get(e['id'], '')}" + ('(没抠到主体，跳过)' if ok is False else f'(跳过：{ok})' if isinstance(ok, str) else ''))
    return notes

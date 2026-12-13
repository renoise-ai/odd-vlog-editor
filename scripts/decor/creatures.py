"""物体配包装 D10 人 / D11 动物：头顶情绪小符号，跟着头走，按素材里真实发生的动作挑符号。

D10 人：汗滴飞溅、问号、思绪团、强调线（白三角）、白色小花冠、跑动时被踢出的毛笔歌词字（07、甜啦啦、一年秋）
D11 动物：受击红闪 + 生气符号、问号乱转后转正、睡觉 Z、晕眩烟圈、像素爱心血条、惊讶线（一年秋、甜啦啦、旷野）

做法：
  1 抠主体（NEEDS subject，轨道跨几个镜头位就抠几个）+ 每 3 帧开放词表找一次头/脸/手 → 逐帧头的位置和大小
    （检测到的头相对主体重心的偏移逐帧插值，再加上主体重心的真实运动，所以头被挡、没认出来的帧也跟得住）；
  2 用简单可复现的量判断主体在干什么（光流扣掉背景运动后的身体位移、身体内部动作、头相对身体的转动、急停、急抖、
    腿部蹬地峰值、有没有手碰它、躺着还是站着、脸朝不朝镜头），按「原片这个符号的道理」挑符号，日志写清楚为什么；
    spec 写 kind 时直接用，模板 note 里写的符号在素材状态也说得通时优先用它；
  3 每种符号的形状、尺寸、颜色、节奏取原片逐帧实测（逐帧记录/a1_tianlala.md 4.x、a3_autumn.md 4.6-4.7、a6_wild.md 4.6/4.12、
    notes/07.md 第 4 节），尺寸按原片卡片宽（972px）量、再按头的大小相对原片缩放（限制在 0.7-1.4 倍）。
受击红闪直接用 effects.red_hit，生气符号直接用 openers/autumn.py 的 anger_mark 和 ANGER 排布，毛笔字用 openers/sweet.py 的 brush_mask。
"""
import math, os
import cv2
import numpy as np
from PIL import Image, ImageDraw
from common import FPS
import props
import effects as fx
from openers.base import Track, ease_out, paste
from openers.autumn import anger_mark, ANGER
from layers import detect_frames as _detect
from props import soft_rgba as _soft
from openers.sweet import brush_mask, _pick_font

U0 = 972.0                      # 原片卡片宽（一年秋 972，甜啦啦 942，旷野 976），像素尺寸按这个宽度量
HEAD_V = ['face', 'head', 'cat face', 'dog face', 'animal head']
PEOPLE = ['person']
ANIMALS = ['cat', 'dog', 'cow', 'sheep', 'horse', 'bird', 'duck']

# 各符号原片里：(符号尺寸 / 卡片宽, 原片那颗头的宽 / 卡片宽)，实际尺寸 = 符号尺寸 × clip(头宽 / 原片头宽, 0.7, 1.4)
SIZE = {'question': (100 / U0, 0.08), 'question_big': (225 / U0, 0.12), 'question_red': (0.08, 0.10), 'question_pop': (0.114, 0.15),
        'zzz': (75 / U0, 0.22), 'dizzy': (0.21, 0.08), 'hearts': (64 / U0, 0.10), 'sweat': (60 / U0, 0.05), 'emph': (110 / U0, 0.25),
        'flowers': (0.042, 0.20), 'thought': (0.115, 0.05), 'anger': (0.085, 0.28), 'kick': (120 / U0, 0.20)}
ZH_LABEL = {'person': '人', 'dog': '狗', 'cat': '猫', 'cow': '牛', 'sheep': '羊', 'horse': '马', 'bird': '鸟', 'duck': '鸭子',
            'face': '人脸', 'statue': '雕像', 'sculpture': '雕像'}
ZH = {'question': '问号', 'zzz': '睡觉 Z', 'dizzy': '晕眩烟圈', 'hearts': '像素爱心血条', 'hit': '受击红闪 + 生气符号',
      'emph': '惊讶强调线', 'sweat': '汗滴飞溅', 'thought': '思绪团', 'flowers': '白色小花冠', 'kick': '踢出歌词字'}
# 头比原片小时最多缩到几倍：晕眩圈、强调线、汗滴、小花、踢出的字在原片里已经是刚好看得清的大小，不再往下缩
SIZE_MIN = {'dizzy': 1.0, 'emph': 0.9, 'sweat': 1.0, 'flowers': 1.0, 'kick': 1.0}
# 模板 note 里的字 → 原片用的符号
NOTE_KIND = (('问号', 'question'), ('Z', 'zzz'), ('睡', 'zzz'), ('晕眩', 'dizzy'), ('烟圈', 'dizzy'), ('血条', 'hearts'), ('像素', 'hearts'),
             ('气炸', 'hit'), ('生气', 'hit'), ('三角', 'emph'), ('惊讶', 'emph'), ('强调线', 'emph'), ('汗', 'sweat'), ('水滴', 'sweat'),
             ('小花', 'flowers'), ('思绪', 'thought'), ('乱麻', 'thought'), ('踢出', 'kick'), ('歌词', 'kick'))


def _smooth(a, r=2):
    a = np.asarray(a, np.float64)
    if len(a) < 3: return a
    k = np.array([1, 2, 3, 2, 1][2 - min(r, 2):3 + min(r, 2)], np.float64); k /= k.sum()
    p = len(k) // 2
    return np.convolve(np.pad(a, p, mode='edge'), k, mode='valid')


# ======================================================================
# 头的逐帧位置 + 动作判断
# ======================================================================

_CAS = {}


def _faces(frame, person, box):
    """OpenCV 自带 Haar 级联找脸：人 = 正脸 + 左右侧脸，动物 = 猫正脸。只在主体框上 60% 的放大裁切里找（预览分辨率下脸太小）。
    返回 [((x0,y0,x1,y1), 是否正脸)]，原图像素。"""
    names = ['haarcascade_frontalface_alt2.xml', 'haarcascade_profileface.xml'] if person else ['haarcascade_frontalcatface_extended.xml']
    for nm in names:
        if nm not in _CAS: _CAS[nm] = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, nm))
    h, w = frame.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    x0, y0 = int(max(0, box[0] - 0.1 * bw)), int(max(0, box[1] - 0.05 * bh))
    x1, y1 = int(min(w, box[2] + 0.1 * bw)), int(min(h, box[1] + 0.6 * bh))
    if x1 - x0 < 16 or y1 - y0 < 16: return []
    crop = frame[y0:y1, x0:x1]
    sc = float(np.clip(480 / max(crop.shape[:2]), 0.5, 4.0))
    g = cv2.equalizeHist(cv2.cvtColor(cv2.resize(crop, (int(crop.shape[1] * sc), int(crop.shape[0] * sc)), interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2GRAY))
    mn = max(20, int(0.08 * g.shape[1]))
    out = []
    for nm in names:
        c = _CAS[nm]
        for flip in ((False, True) if 'profile' in nm else (False,)):
            gg = np.ascontiguousarray(g[:, ::-1]) if flip else g
            for x, y, ww, hh in c.detectMultiScale(gg, 1.08, 4, minSize=(mn, mn)):
                if flip: x = g.shape[1] - x - ww
                out.append(((x0 + x / sc, y0 + y / sc, x0 + (x + ww) / sc, y0 + (y + hh) / sc), 'frontal' in nm or 'cat' in nm))
    return out


def _geo_head(mb, ds, d=None):
    """蒙版几何估头（没认出脸时用）。
    人、蒙版是检测框椭圆时（d 为 None）：头是最上面那块「够粗」的部分——距离变换 ≥ 0.17 倍躯干宽的像素里最靠上的一段，
    取其中最粗的点当头心、2 倍粗细当头宽；举起的手臂不够粗，自然被跳过。
    动物（d = _head_dir 定出的头的方向）：从身体最粗的地方沿 d 往外，最远 40% 的那一截就是头（低头吃草的马头在左下、
    躺着的猫头在一端），取它外接框的中心当头心、0.8 倍外接框长边当头宽（头顶 = 框顶，符号贴在头旁边、不压在脸上）。
    返回 (x, y, 头宽) 像素。"""
    ys, xs = np.nonzero(mb)
    if not len(ys): return (0.0, 0.0, 1.0)
    dt = cv2.distanceTransform(mb, cv2.DIST_L2, 5)
    rows = np.bincount(ys)
    torso = float(np.median(rows[rows > 0]))
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    if d is not None:
        ty, tx = np.unravel_index(int(np.argmax(dt)), dt.shape)
        pr = (xs - tx) * d[0] + (ys - ty) * d[1]
        sel = pr >= 0.6 * pr.max()
        ext = max(x1 - x0, y1 - y0)
        sx, sy = xs[sel], ys[sel]
        hw = float(np.clip(0.8 * max(np.ptp(sx), np.ptp(sy)) + 1, 0.12 * ext, 0.5 * ext))
        return (float((sx.min() + sx.max() + 1) / 2 * ds), float((sy.min() + sy.max() + 1) / 2 * ds), float(hw * ds))
    thr = 0.17 * torso
    cy_, cx_ = np.nonzero(dt >= thr)
    if not len(cy_): cy_, cx_ = ys, xs
    yt = cy_.min()
    band = dt.copy(); band[:yt] = 0; band[int(yt + 0.5 * torso) + 1:] = 0
    yy, xx = np.unravel_index(int(np.argmax(band)), band.shape)
    r = float(max(band[yy, xx], 1.0))
    hw = float(np.clip(2.1 * r, 0.1 * (y1 - y0), 0.5 * (y1 - y0)))
    return (float(xx * ds), float((yy - 0.15 * r) * ds), float(hw * ds))


def _dir_zh(d):
    a = math.degrees(math.atan2(d[1], d[0])) % 360
    return ['右', '右下', '下', '左下', '左', '左上', '上', '右上'][int(((a + 22.5) % 360) // 45)]


def _head_dir(ctx, ms, k0, ds, labels, lead=0.0):
    """动物的头朝哪个方向（相对身体最粗处，整段定一次），返回单位向量 (dx, dy)。
    先问开放词表检测「马头 / 狗头 / 猫头……」：整只动物会被框成头（置信度最高那个），但第二档里落在身体上、不到身体框 60% 大的
    那个小框就是真的头（低头的马头、躺着的猫头都认得出，置信度只有 0.03-0.1，所以只用它定方向，不直接当头框）；
    取首、中、尾 3 帧，各帧身体最粗处指向小框中心的方向取平均，方向一致才用。
    认不出时退回蒙版形状：16 个方向各取最远 30% 的那一截，按粗（头比腿、尾巴粗）+ 动得多（嗅、嚼、转头）
    − 贴着蒙版最下沿（站地的腿）− 被画框切断的帧占比（切口处显得粗，但头不会在画外）+ 朝移动方向 打分。"""
    w, h = ctx.w, ctx.h
    n = len(ms)
    idx = sorted({0, n // 2, n - 1})
    det = _detect([ctx.frames[k0 + i] for i in idx], [f'{l} head' for l in labels], conf=0.02) or [[] for _ in idx]
    vs = []
    for i, objs in zip(idx, det):
        mb = ms[i]
        ys, xs = np.nonzero(mb)
        if len(ys) < 30: continue
        dt = cv2.distanceTransform(mb, cv2.DIST_L2, 5)
        ty, tx = np.unravel_index(int(np.argmax(dt)), dt.shape)
        ba = (np.ptp(xs) + 1) * (np.ptp(ys) + 1)
        best = None
        for o in objs:
            x0, y0, x1, y1 = o['box'][0] * w / ds, o['box'][1] * h / ds, o['box'][2] * w / ds, o['box'][3] * h / ds
            cx_, cy_ = (x0 + x1) / 2, (y0 + y1) / 2
            if not 0.02 * ba <= (x1 - x0) * (y1 - y0) <= 0.6 * ba: continue
            if not mb[int(np.clip(cy_, 0, mb.shape[0] - 1)), int(np.clip(cx_, 0, mb.shape[1] - 1))]: continue
            if best is None or o['conf'] > best[0]: best = (o['conf'], cx_, cy_)
        if best:
            v = np.array([best[1] - tx, best[2] - ty], float)
            if np.linalg.norm(v) > 0.5 * dt.max(): vs.append(v / np.linalg.norm(v))
    if vs:
        m_ = np.mean(vs, axis=0)
        if np.linalg.norm(m_) > 0.7: return tuple(m_ / np.linalg.norm(m_)), '检测到头'
    mb = ms[n // 2]
    ys, xs = np.nonzero(mb)
    if len(ys) < 30: return None, ''
    dt = cv2.distanceTransform(mb, cv2.DIST_L2, 5)
    ty, tx = np.unravel_index(int(np.argmax(dt)), dt.shape); rT = float(dt.max())
    mot, cnt = np.zeros(mb.shape, np.float32), 0
    for i in range(1, n, max(1, n // 8)):
        g0 = cv2.cvtColor(ctx.frames[k0 + i - 1], cv2.COLOR_RGB2GRAY)[::ds, ::ds]; g1 = cv2.cvtColor(ctx.frames[k0 + i], cv2.COLOR_RGB2GRAY)[::ds, ::ds]
        fl = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        m_ = ms[i].astype(bool)
        if m_.sum() < 10: continue
        mot += np.linalg.norm(fl - np.median(fl[m_], axis=0), axis=2)[:mb.shape[0], :mb.shape[1]]; cnt += 1
    mbase = max(1e-3, float(np.median(mot[ys, xs]))) if cnt else 1.0
    ybot, ytop = ys.max(), ys.min()

    def far(m, d):
        yy, xx = np.nonzero(m)
        if len(yy) < 20: return None
        dd = cv2.distanceTransform(m, cv2.DIST_L2, 5); cy_, cx_ = np.unravel_index(int(np.argmax(dd)), dd.shape)
        pr = (xx - cx_) * d[0] + (yy - cy_) * d[1]
        return yy[pr >= 0.7 * pr.max()], xx[pr >= 0.7 * pr.max()]
    best = None
    for q in range(16):
        a = 2 * math.pi * q / 16; d = (math.cos(a), math.sin(a))
        f = far(mb, d)
        if f is None or len(f[0]) < 5: continue
        sy, sx = f
        th = float(dt[sy, sx].max()) / rT
        mv = float(np.median(mot[sy, sx])) / mbase if cnt else 1.0
        bot = float(np.mean(sy >= ybot - 0.1 * (ybot - ytop)))
        cut = 0
        for m in ms[::max(1, n // 6)]:
            g = far(m, d)
            if g is not None: cut += float(np.mean((g[1] <= 0) | (g[1] >= m.shape[1] - 1) | (g[0] <= 0) | (g[0] >= m.shape[0] - 1))) > 0.03
        cut /= len(ms[::max(1, n // 6)])
        sc = th + 0.25 * mv - 0.6 * bot - cut + (0.15 if lead and lead * d[0] > 0.3 else 0.0)
        if best is None or sc > best[0]: best = (sc, d)
    return (best[1], '按蒙版形状') if best else (None, '')


def _lead(ctx, ms, k0, ds):
    """主体相对背景的横向移动方向（几帧光流抽样）：+1 向右、-1 向左、0 不怎么横移。"""
    vs, size = [], np.sqrt(max(1, np.median([m_.sum() for m_ in ms])))
    for i in range(1, len(ms), 3):
        g0 = cv2.cvtColor(ctx.frames[k0 + i - 1], cv2.COLOR_RGB2GRAY)[::ds, ::ds]; g1 = cv2.cvtColor(ctx.frames[k0 + i], cv2.COLOR_RGB2GRAY)[::ds, ::ds]
        fl = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mb = ms[i].astype(bool); out = ~cv2.dilate(ms[i], np.ones((9, 9), np.uint8)).astype(bool)
        if mb.sum() > 10 and out.sum() > 50: vs.append(np.median(fl[mb][:, 0]) - np.median(fl[out][:, 0]))
    v = float(np.median(vs)) if vs else 0.0
    return float(np.sign(v)) if abs(v) > 0.006 * size else 0.0


def _main_blob(mb):
    n_, lab, st, _ = cv2.connectedComponentsWithStats(mb, 8)
    return (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8) if n_ > 2 else mb


def _box_masks(ctx, ks, labels, ds, whole=False, avoid=None):
    """没有逐帧抠图（抠图失败、素材中途切了画面、没装抠图环境）时按检测框跟主体：每 2 帧检测一次，第一帧挑最大最可信的框，
    之后每帧接和上一帧重合最多的框（素材中途切了画面就换成新画面里最主要的那个）；框里画内切椭圆当蒙版。whole：只要不贴左右画框边的（完整的一只）；avoid：避开这个框（像素）。
    人物轨道另外认脸和雕像（石雕人脸、面具也算人脸）：框是脸、或矮胖的雕像框（近景头像）时整个框就是头。
    返回 (蒙版列表, 每帧框定的头 (x, y, 宽) 或 None, 第一帧挑中的类别)；没找到返回 None。"""
    w, h = ctx.w, ctx.h
    kk = ks[::2] if ks[-1] in ks[::2] else ks[::2] + [ks[-1]]
    vocab = list(labels) + (['face', 'statue', 'sculpture'] if 'person' in labels else [])
    det = _detect([ctx.frames[k] for k in kk], vocab, conf=0.25)
    if det is None: return None

    def iou(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return ix * iy / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy)
    cands = []
    for objs in det:
        c = []
        for o in objs:
            b = [o['box'][0] * w, o['box'][1] * h, o['box'][2] * w, o['box'][3] * h]
            if (b[2] - b[0]) * (b[3] - b[1]) < 0.004 * w * h: continue
            if whole and (b[0] < 0.01 * w or b[2] > 0.99 * w): continue
            if avoid is not None and iou(b, avoid) > 0.3: continue
            c.append((o['label'], b, o['conf']))
        cands.append(c)
    first = next((i for i, c in enumerate(cands) if c), None)
    if first is None: return None
    score = lambda c: c[2] ** 0.5 * ((c[1][2] - c[1][0]) * (c[1][3] - c[1][1])) ** 0.5
    cur = max(cands[first], key=score)
    chosen = [None] * len(kk); chosen[first] = cur
    for i in list(range(first + 1, len(kk))) + list(range(first - 1, -1, -1)):
        ref = chosen[i - 1] if i > first else chosen[i + 1]
        if not cands[i]: chosen[i] = ref; continue
        top_ = max(cands[i], key=score)
        nxt = max(cands[i], key=lambda c: iou(c[1], ref[1]))
        # 接着跟上一帧那个；素材中途切了画面（上一帧的框这里没有了）就换成这一帧最主要的那个
        chosen[i] = nxt if iou(nxt[1], ref[1]) > 0.3 and score(nxt) >= 0.5 * score(top_) else top_
    gh, gw = (h + ds - 1) // ds, (w + ds - 1) // ds
    ms, heads = [], []
    for k in ks:
        lb, b, _ = chosen[min(range(len(kk)), key=lambda q: abs(kk[q] - k))]
        m = np.zeros((gh, gw), np.uint8)
        cv2.ellipse(m, (int((b[0] + b[2]) / 2 / ds), int((b[1] + b[3]) / 2 / ds)), (max(1, int((b[2] - b[0]) / 2 / ds)), max(1, int((b[3] - b[1]) / 2 / ds))), 0, 0, 360, 1, -1)
        ms.append(m)
        bw, bh = b[2] - b[0], b[3] - b[1]
        heads.append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, 0.9 * bw) if lb == 'face' or (lb in ('statue', 'sculpture') and bh < 1.3 * bw) else None)
    return ms, heads, cur[0]


def _subject(ctx, ks, labels, ds):
    """逐帧主体蒙版（ds 倍下采样，uint8 0/1）：先用抠图；两成以上的帧抠不到时退到检测框。
    主体只露半身在左右画框边（蒙版贴着边、宽不到 0.3 画宽，过半的帧如此）时换成画面里完整的另一只，没有就不画。
    返回 (蒙版列表, 每帧框定的头或 None, 说明)；画不了时蒙版列表为 None、说明写原因。"""
    w = ctx.w
    raw = [ctx.mask('subject', k) for k in ks]
    ms = [None if m is None else _main_blob((m[::ds, ::ds] > 0.5).astype(np.uint8)) for m in raw]
    heads, how = [None] * len(ks), ''
    # 两成以上的帧抠不到（抠丢了、素材中途切了画面主体不见了）：按检测框跟，切了画面就跟新画面里的主体
    if sum(m is not None and m.sum() >= 20 for m in ms) < max(3, 0.8 * len(ks)):
        got = _box_masks(ctx, ks, labels, ds)
        if got is None: return None, None, '没抠到主体，检测也没认出' + '、'.join(ZH_LABEL.get(l, l) for l in labels[:3])
        ms, heads, lb = got; how = f'没抠到主体，按检测到的{ZH_LABEL.get(lb, lb)}框定头'
    gw = ms[0].shape[1]
    cut = []
    for m in ms:
        if m is None or m.sum() < 20: continue
        xs = np.nonzero(m.any(0))[0]
        cut.append((xs[0] <= 0 or xs[-1] >= gw - 1) and (xs[-1] - xs[0] + 1) < 0.3 * gw)
    if cut and np.mean(cut) > 0.5:
        valid = [m for m in ms if m is not None and m.sum() >= 20]
        ys_, xs_ = np.nonzero(valid[len(valid) // 2])
        got = _box_masks(ctx, ks, labels, ds, whole=True, avoid=[xs_.min() * ds, ys_.min() * ds, (xs_.max() + 1) * ds, (ys_.max() + 1) * ds])
        if got is None: return None, None, '主体只露半身在画框边，画面里没有完整的另一只'
        ms, heads, lb = got; how = f'主体只露半身在画框边，换成画面里完整的{ZH_LABEL.get(lb, lb)}（按检测框定头）'
    return ms, heads, how


def _analyze(ctx, k0, k1, labels, want_hand=True):
    """返回 dict：head[(x,y,size)]（窗口内逐帧，像素）、mask 统计、动作量；画不了时返回原因（字符串）。"""
    w, h, ds = ctx.w, ctx.h, 4
    ks = list(range(k0, k1))
    ms, boxhead, how = _subject(ctx, ks, labels, ds)
    if ms is None: return how
    cen, area, box = [], [], []
    for i, mb in enumerate(ms):
        if mb is None or mb.sum() < 20:
            ms[i] = mb if mb is not None else np.zeros_like(next(m for m in ms if m is not None))
            cen.append(None); area.append(0); box.append(None); continue
        ys, xs = np.nonzero(mb)
        cen.append((xs.mean() * ds, ys.mean() * ds)); area.append(mb.sum() * ds * ds)
        box.append((xs.min() * ds, ys.min() * ds, (xs.max() + 1) * ds, (ys.max() + 1) * ds))
    ok = [i for i, c in enumerate(cen) if c is not None]
    if len(ok) < max(3, 0.5 * len(ks)): return '没抠到主体'
    for i in range(len(ks)):                       # 个别帧抠丢了：用最近一帧补上
        if cen[i] is None:
            j = min(ok, key=lambda j: abs(j - i)); cen[i], area[i], box[i], ms[i], boxhead[i] = cen[j], area[j], box[j], ms[j], boxhead[j]
    cx, cy = _smooth([c[0] for c in cen]), _smooth([c[1] for c in cen])
    size = float(np.median(np.sqrt(area)))

    # ---- 头：每 2 帧找一次脸（OpenCV Haar：人的正脸、侧脸，猫的正脸；YOLO-World 认脸认头不灵，近景动物整只会被框成一张「脸」），
    #      人再用 YOLO 认帽子（帽子很稳）；都没有就用去掉细肢体（举起的手、尾巴）后的主体顶部 ----
    kk = list(range(k0, k1, 2))
    if kk[-1] != k1 - 1: kk.append(k1 - 1)
    is_person = labels[0] == 'person'
    hats = (_detect([ctx.frames[k] for k in kk], ['hat'], conf=0.3) or [[] for _ in kk]) if is_person else [[] for _ in kk]
    # 人：手里拿着的东西（问号砖、杯子……）会被并进主体蒙版，估头前先把蒙版裁到和它最重合的那个人框里；
    # 动物：找手（被摸）和玩具（球、瓶子、玩偶，在玩）
    pdet = _detect([ctx.frames[k] for k in kk], ['person'], conf=0.3) if is_person else None
    hdet = (_detect([ctx.frames[k] for k in kk], ['hand', 'bottle', 'ball', 'toy', 'plush toy'], conf=0.06) or [[] for _ in kk]) if want_hand else [[] for _ in kk]
    n = len(ks)
    pboxes = []
    for i in range(n):
        objs = pdet[min(range(len(kk)), key=lambda q: abs(kk[q] - k0 - i))] if pdet else []
        best = None
        for o in objs:
            x0, y0, x1, y1 = [int(v / ds) for v in (o['box'][0] * w, o['box'][1] * h, o['box'][2] * w, o['box'][3] * h)]
            ov = ms[i][max(0, y0):y1 + 1, max(0, x0):x1 + 1].sum()
            if best is None or ov > best[0]: best = (ov, (x0, y0, x1, y1))
        pboxes.append(best[1] if best and best[0] > 0.3 * ms[i].sum() else None)
    def clipped(i):
        if pboxes[i] is None: return ms[i]
        x0, y0, x1, y1 = pboxes[i]; m_ = np.zeros_like(ms[i]); m_[max(0, y0):y1 + 1, max(0, x0):x1 + 1] = ms[i][max(0, y0):y1 + 1, max(0, x0):x1 + 1]
        return m_ if m_.sum() > 20 else ms[i]
    ms = [clipped(i) for i in range(n)]
    for i in range(n):
        ys_, xs_ = np.nonzero(ms[i]); box[i] = (xs_.min() * ds, ys_.min() * ds, (xs_.max() + 1) * ds, (ys_.max() + 1) * ds)
    lead = 0.0 if is_person else _lead(ctx, ms, k0, ds)
    # 动物（真蒙版）：先定头朝哪边，再逐帧取那一端；人和检测框椭圆取最上面够粗的那块
    hdir, hwhy = (None, '') if is_person or how.startswith(('没抠到', '主体只露')) else _head_dir(ctx, ms, k0, ds, labels, lead)
    geo = [_geo_head(ms[i], ds, hdir) for i in range(n)]
    hk, hd, hs, face, hand, play = [], [], [], [], [], []
    for k, hobjs, hat in zip(kk, hdet, hats):
        i = k - k0; b = box[i]; mb = ms[i]
        bw, bh = b[2] - b[0], b[3] - b[1]
        gx, gy, gs = geo[i]
        best = None
        for (x0, y0, x1, y1), frontal in _faces(ctx.frames[k], is_person, b):
            fx_, fy_ = (x0 + x1) / 2, (y0 + y1) / 2
            if (x1 - x0) > 0.7 * bw: continue
            sub = mb[int(y0 / ds):int(y1 / ds) + 1, int(x0 / ds):int(x1 / ds) + 1]
            if sub.size == 0 or sub.mean() < 0.3: continue                       # 脸要落在主体上（不是背景里别的人、猫）
            sc = -math.hypot(fx_ - gx, fy_ - gy) / max(gs, 1) + (0.5 if frontal else 0)
            if best is None or sc > best[0]: best = (sc, fx_, fy_, 1.15 * (x1 - x0), frontal)
        if best is None:
            for o in hat:
                x0, y0, x1, y1 = o['box'][0] * w, o['box'][1] * h, o['box'][2] * w, o['box'][3] * h
                sub = mb[max(0, int(y0 / ds)):int(y1 / ds) + 2, max(0, int(x0 / ds)):int(x1 / ds) + 1]
                if not sub.size or sub.mean() < 0.25 or y1 > b[1] + 0.6 * bh: continue
                best = (0, (x0 + x1) / 2, y1 - 0.1 * (y1 - y0), 0.9 * (x1 - x0), False); break
        if best is None and boxhead[i]:                  # 检测框就是脸 / 近景头像
            best = (0, *boxhead[i], True)
        if best:
            hk.append(i); hd.append((best[1] - cx[i], best[2] - cy[i])); hs.append(best[3])
        face.append(bool(best and best[4]))
        if os.environ.get('ODD_DEBUG'): print('包装 调试 头', k, [int(v) for v in b], 'geo', [int(v) for v in geo[i]], 'det', best and [int(v) for v in best[1:4]], flush=True)
        # 手碰着它（被摸）：手框和蒙版重叠；玩具在头边（在玩）：玩具框中心离头不到 1.5 个头宽
        touch = toy = False
        for o in hobjs:
            x0, y0, x1, y1 = [v / ds for v in (o['box'][0] * w, o['box'][1] * h, o['box'][2] * w, o['box'][3] * h)]
            if o['label'] == 'hand':
                sub = mb[max(0, int(y0)):int(y1) + 1, max(0, int(x0)):int(x1) + 1]
                if o['conf'] >= 0.08 and sub.size and sub.mean() > 0.15: touch = True
            elif o['conf'] >= 0.15 and (x1 - x0) * (y1 - y0) < 0.25 * mb.size:
                if math.hypot((x0 + x1) / 2 * ds - gx, (y0 + y1) / 2 * ds - gy) < 1.5 * gs: toy = True
        play.append(toy)
        hand.append(touch)
    if len(hk) >= 0.3 * len(kk):
        dx = np.interp(range(n), hk, [d[0] for d in hd]); dy = np.interp(range(n), hk, [d[1] for d in hd])
        hsz = np.interp(range(n), hk, hs)
        src = f'认出头 {len(hk)}/{len(kk)} 次'
    else:
        dx = [geo[i][0] - cx[i] for i in range(n)]; dy = [geo[i][1] - cy[i] for i in range(n)]; hsz = [geo[i][2] for i in range(n)]
        src = '没认出脸，按蒙版形状估头' + (f'（{hwhy}朝{_dir_zh(hdir)}，取身体那一端）' if hdir is not None else '')
    if how: src = how + '；' + src
    hx = cx + _smooth(dx, 2); hy = cy + _smooth(dy, 2); hsz = _smooth(hsz, 2)
    hsz = np.clip(hsz, 0.03 * w, 0.6 * w)
    # 头在左右画框外（只拍到身子）：符号没有地方贴
    top_cut = [b[1] <= ds for b in box]                      # 蒙版顶着画面上沿、头又估在上沿：头在画外（只拍到腰腿）
    if np.mean((hx < 0.25 * hsz) | (hx > w - 0.25 * hsz) | ((hy < 0.3 * hsz) & np.array(top_cut))) > 0.5: return '头在画框外，只拍到身子'

    # ---- 光流：扣掉背景（运镜、手持）后的身体位移、身体内部动作、腿部动作 ----
    rel, act, leg, legpt, vel = [0.0], [0.0], [0.0], [None], [(0.0, 0.0)]
    g_prev = cv2.cvtColor(ctx.frames[k0], cv2.COLOR_RGB2GRAY)[::ds, ::ds]
    for i in range(1, n):
        g = cv2.cvtColor(ctx.frames[k0 + i], cv2.COLOR_RGB2GRAY)[::ds, ::ds]
        fl = cv2.calcOpticalFlowFarneback(g_prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        g_prev = g
        mb = ms[i].astype(bool)
        outer = ~cv2.dilate(ms[i], np.ones((9, 9), np.uint8)).astype(bool)
        bg = np.median(fl[outer], axis=0) if outer.sum() > 50 else np.zeros(2)
        fgv = np.median(fl[mb], axis=0) if mb.sum() > 10 else bg
        rv = (fgv - bg) * ds
        vel.append((float(rv[0]), float(rv[1])))
        rel.append(float(np.hypot(*rv)) / size)
        res = np.linalg.norm(fl - fgv, axis=2) * ds
        act.append(float(res[mb].mean()) / size if mb.sum() > 10 else 0.0)
        ys, xs = np.nonzero(mb)
        if len(ys):
            lo = ys >= ys.min() + 0.7 * (ys.max() - ys.min())
            lm = res[ys[lo], xs[lo]]
            leg.append(float(lm.mean()) / size if len(lm) else 0.0)
            j = int(np.argmax(lm)) if len(lm) else 0
            legpt.append((xs[lo][j] * ds, ys[lo][j] * ds) if len(lm) else None)
        else:
            leg.append(0.0); legpt.append(None)
    rel, act, leg = np.array(rel), np.array(act), np.array(leg)
    # 朝镜头走来/走远：主体大小的变化（2D 位移看不出来）
    sq = _smooth(np.sqrt(np.maximum(area, 1)), 2)
    zoom = float(np.median(np.abs(np.diff(sq)) / np.maximum(sq[1:], 1))) if n > 2 else 0.0
    hrel = np.hypot(np.diff(_smooth(dx, 1)), np.diff(_smooth(dy, 1))) / np.maximum(hsz[1:], 1) if n > 2 else np.zeros(1)
    # 急停：前 5 帧平均位移大、后 4 帧掉到 1/3 以下；急抖：相邻两帧速度矢量突变（被撞、扑）
    stop = None
    for i in range(5, n - 3):
        a, b = rel[i - 5:i].mean(), rel[i:i + 4].mean()
        if a > 0.035 and b < 0.35 * a: stop = i; break
    v = np.array(vel)
    jerk = np.r_[0, 0, np.linalg.norm(v[2:] - v[:-2], axis=1)] / size if n > 2 else np.zeros(n)
    jk = int(np.argmax(jerk))
    jerk_ok = jerk[jk] > 0.15 and jerk[jk] > 4.0 * (np.median(jerk) + 1e-4)
    # 腿部蹬地峰值：比中位数高 1.3 倍、彼此隔 3 帧以上
    peaks = []
    base = np.median(leg[1:]) if n > 2 else 0
    for i in range(1, n - 1):
        if leg[i] >= leg[i - 1] and leg[i] >= leg[i + 1] and leg[i] > 1.3 * base and leg[i] > 0.01 and legpt[i] is not None:
            if peaks and i - peaks[-1] < 3:
                if leg[i] > leg[peaks[-1]]: peaks[-1] = i
                continue
            peaks.append(i)
    bxs = np.array([b for b in box], np.float64)
    aspect = float(np.median((bxs[:, 2] - bxs[:, 0]) / np.maximum(bxs[:, 3] - bxs[:, 1], 1)))
    edge = float(np.mean([(b[0] < 0.01 * w) + (b[2] > 0.99 * w) + (b[1] < 0.01 * h) + (b[3] > 0.99 * h) >= 2 for b in box]))
    return dict(head=[(float(hx[i]), float(hy[i]), float(hsz[i])) for i in range(n)], size=size, src=src,
                rel=float(np.median(rel[1:])) + zoom if n > 1 else 0.0, zoom=zoom, leg=float(np.median(leg[1:])) if n > 1 else 0.0, rel_max=float(rel.max()), act=float(np.median(act[1:])) if n > 1 else 0.0,
                look=float(np.median(hrel)) if len(hrel) else 0.0, stop=stop, jerk=jk if jerk_ok else None, jerk_v=float(jerk[jk]),
                peaks=peaks, legpt=legpt, vel=vel, aspect=aspect, touch=float(np.mean(hand)) if hand else 0.0, play=float(np.mean(play)) if play else 0.0,
                face=float(np.mean(face)) if face else 0.0, frac=float(np.median(area)) / (w * h), edge=edge, masks=ms, n=n)


def _note_kind(spec):
    txt = (spec.get('note') or '') + (spec.get('target') or '')
    for key, kd in NOTE_KIND:
        if key in txt: return kd
    return None


def _choose(spec, st, animal, has_text):
    """按素材里的动作挑符号，返回 (kind, 理由)。每条规则对应原片这个符号出现的道理。"""
    r, a, lk = st['rel'], st['act'], st['look']
    desc = (f"身体位移 {r:.3f}（含远近 {st['zoom']:.3f}）、身体内部动作 {a:.3f}、腿 {st['leg']:.3f}、头相对身体转动 {lk:.3f}（体长/帧），"
            f"蹬地 {len(st['peaks'])} 次、宽高比 {st['aspect']:.1f}、正脸 {st['face']:.0%}、占画面 {st['frac']:.0%}、有手碰 {st['touch']:.0%}、玩具在嘴边 {st['play']:.0%}")
    fits = {}
    if animal:
        if st['touch'] >= 0.25: fits['hearts'] = f"有手在摸它（{st['touch']:.0%} 的检测帧手和它重叠）→ 被宠爱，爱心血条逐颗点亮"
        elif st['play'] >= 0.4: fits['hearts'] = f"玩具就在嘴边（{st['play']:.0%} 的检测帧）→ 在玩、开心值涨满，爱心血条逐颗点亮"
        if st['jerk'] is not None: fits['hit'] = f"第 {st['jerk']} 帧身体突然一抖（速度突变 {st['jerk_v']:.2f}）→ 像被砸中，红闪 + 生气符号"
        if st['stop'] is not None: fits['dizzy'] = f"第 {st['stop']} 帧从快跑突然停下 → 撞晕了，晕眩烟圈"
        elif st['aspect'] > 1.25 and r < 0.03 and a > 0.03: fits['dizzy'] = f"躺着（宽高比 {st['aspect']:.1f}）还在翻滚扭动 → 滚晕了，晕眩烟圈"
        if r < 0.008 and a < 0.008 and lk < 0.01: fits['zzz'] = '身体和头都几乎不动' + ('、躺着' if st['aspect'] > 1.25 else '') + ' → 睡着了，Z 上飘'
        if r < 0.035 and lk >= 0.012: fits['question'] = '身体没怎么走、头在转来转去 → 在张望，问号乱转后转正'
        elif r < 0.035 and 'zzz' not in fits: fits['question'] = '站着不怎么动 → 发愣，问号'
        if r >= 0.035: fits['emph'] = '在跑/冲 → 惊讶强调线'
        order = ['hearts', 'hit', 'dizzy', 'zzz', 'question', 'emph']
    else:
        if r >= 0.04 and len(st['peaks']) >= 2 and has_text: fits['kick'] = f"在跑（位移 {r:.3f}），腿蹬了 {len(st['peaks'])} 下 → 每蹬一下踢出一个歌词字"
        if st['aspect'] > 1.3 and r < 0.035: fits['dizzy'] = f"人趴着/躺着（宽高比 {st['aspect']:.1f}）→ 摔懵了，晕眩烟圈"
        if r >= 0.035 or a >= 0.03: fits['sweat'] = '在走/骑车/跳（身体在动）→ 头边汗滴飞溅'
        close = st['frac'] > 0.06 and st['face'] >= 0.3
        if close and a >= 0.02 and r < 0.035: fits['emph'] = '脸朝镜头、身体不走但脸和手在动 → 在做表情/比划，强调线'
        if close and a < 0.025 and r < 0.035: fits['flowers'] = '脸朝镜头、安安静静 → 头顶开一圈小花'
        # 人的头位置抖动底噪约 0.02（蒙版估头），转头要明显超过它才算
        if r < 0.035 and lk >= 0.03: fits['question'] = '人站着、头在转 → 在找什么，问号'
        if r < 0.035 and lk < 0.03 and a < 0.025: fits['thought'] = '人站着不动、头也不怎么动 → 在发呆，思绪团'
        order = ['kick', 'dizzy', 'emph', 'sweat', 'flowers', 'question', 'thought']
    if spec.get('kind'):
        k = spec['kind']; return k, f"{desc}；计划指定 {ZH.get(k, k)}" + (f"（素材状态：{fits[k]}）" if k in fits else '（素材状态不完全吻合，按指定画）')
    nk = _note_kind(spec)
    if nk in fits: return nk, f"{desc}；{fits[nk]}（和原片这一镜同一种符号）"
    for k in order:
        if k in fits: return k, f"{desc}；{fits[k]}" + (f"（原片这里是{ZH.get(nk, nk)}，素材里没有对应动作，换成这个）" if nk else '')
    return None, desc


# ======================================================================
# 符号画法
# ======================================================================

def _poly_stroke(d, pts, fill, outline, wd):
    d.polygon(pts, fill=fill)
    if wd > 0:
        d.line(list(pts) + [pts[0]], fill=outline, width=max(1, int(round(wd))), joint='curve')
        for x, y in pts: d.ellipse([x - wd / 2, y - wd / 2, x + wd / 2, y + wd / 2], fill=outline)


def question_img(h_px, style='white'):
    """问号：白色（一年秋，白色粗圆头带浅灰立体，Apple ❔ 和原片同一造型）、红色（旷野，纯红 ❓）；高 h_px。
    白色款按原片加一圈 1-2px 的浅灰边（f376 放大对照）。"""
    im = props.emoji('❓' if style == 'red' else '❔', h_px)
    if style == 'red':
        a = np.array(im).astype(np.float32)
        a[..., 0] = np.clip(a[..., 0] * 0.97 + 8, 0, 255); a[..., 1] *= 0.15; a[..., 2] *= 0.3      # 原片 (243,2,11) 更纯
        return Image.fromarray(a.clip(0, 255).astype(np.uint8), 'RGBA')
    pad = max(2, int(h_px * 0.03))
    out = Image.new('RGBA', (im.width + 2 * pad, im.height + 2 * pad), (0, 0, 0, 0))
    al = np.array(im.split()[3])
    rim = cv2.dilate(np.pad(al, pad), np.ones((2 * max(1, int(h_px * 0.012)) + 1,) * 2, np.uint8))
    rl = Image.new('RGBA', out.size, (165, 165, 168, 0)); rl.putalpha(Image.fromarray(rim))
    out.alpha_composite(rl); out.alpha_composite(im, (pad, pad))
    return out


def z_img(px, alpha=1.0, gray=False):
    """睡觉 Z（甜啦啦 f246-f262）：粗斜体块状 Z，白底带浅灰下部渐变，黑描边约 3px，左下方黑色立体厚边 3-4px；
    第二个小 z 是半透明灰色、无厚边。px = Z 的高。"""
    def fn(d, im, k):
        S = im.size[0]; m = S * 0.12; s = S - 2 * m; t = 0.27
        P = [(0, 0), (1, 0), (1, t), (0.42, 1 - t), (1, 1 - t), (1, 1), (0, 1), (0, 1 - t), (0.58, t), (0, t)]
        sk = lambda x, y: (m + s * 0.78 * (x + 0.30 * (1 - y)) - s * 0.02, m + s * y)
        pts = [sk(x, y) for x, y in P]
        ol = 3 / U0 * S / (75 / U0) * 0.75 / max(1e-3, s / S)
        if not gray:
            ex = (-0.075 * s, 0.06 * s)
            _poly_stroke(d, [(x + ex[0], y + ex[1]) for x, y in pts], (14, 14, 14, 255), (14, 14, 14, 255), ol * 1.6)
            _poly_stroke(d, pts, (250, 250, 250, 255), (14, 14, 14, 255), ol)
        else:
            _poly_stroke(d, pts, (200, 200, 200, 255), (150, 150, 150, 255), ol * 0.8)
    im = props._ss(fn, int(px * 1.25), int(px * 1.25), 3)
    if not gray:                                  # 下半部浅灰（原片字身下部 ≈ 215 灰）
        a = np.array(im).astype(np.float32); yy = np.linspace(0, 1, a.shape[0])[:, None]
        white = (a[..., 0] > 200)
        a[..., :3] -= (np.clip(yy - 0.45, 0, 1) * 70)[..., None] * white[..., None]
        im = Image.fromarray(a.clip(0, 255).astype(np.uint8), 'RGBA')
    if alpha < 1:
        im.putalpha(im.split()[3].point(lambda v: int(v * alpha)))
    return im


HEART = ['.XX..XX.', 'XXXXXXXX', 'XXXXXXXX', 'XXXXXXXX', '.XXXXXX.', '..XXXX..', '...XX...']


def pixel_heart(cell, lit):
    """像素心（甜啦啦 4.2）：8×7 格的经典游戏心 + 1 格黑描边 = 10×9 格；点亮红 (225,20,20)、空心灰 (190,190,190)，左上 1 格白高光；最近邻放大。"""
    g = np.zeros((9, 10, 4), np.uint8)
    inner = np.zeros((9, 10), bool)
    for r, row in enumerate(HEART):
        for c, ch in enumerate(row):
            if ch == 'X': inner[r + 1, c + 1] = True
    border = cv2.dilate(inner.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~inner
    g[inner] = (225, 20, 20, 255) if lit else (190, 190, 190, 255)
    g[border] = (10, 10, 10, 255)
    g[2, 2] = (255, 255, 255, 255)
    if lit: g[6, 6:8] = (178, 12, 12, 255); g[5, 7:9] = (178, 12, 12, 255)    # 右下暗一档（原片点亮的心右下偏深）
    else: g[6, 6:8] = (150, 150, 150, 255); g[5, 7:9] = (150, 150, 150, 255)
    im = Image.fromarray(g, 'RGBA')
    return im.resize((max(10, int(round(10 * cell))), max(9, int(round(9 * cell)))), Image.NEAREST)


def pixel_bubble(cell):
    """像素对话气泡（甜啦啦 4.3）：白色阶梯圆角矩形 + 黑像素描边，左下 3 格阶梯小尾巴，中间一颗红像素心。约 23×15 格。"""
    W_, H_ = 23, 17
    g = np.zeros((H_, W_, 4), np.uint8)
    body = np.zeros((H_, W_), bool)
    body[1:13, 2:21] = True; body[2:12, 1:22] = True
    body[13, 4:6] = True; body[14, 3:5] = True; body[15, 2:4] = True      # 尾巴
    border = cv2.dilate(body.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~body
    g[body] = (255, 255, 255, 255); g[border] = (10, 10, 10, 255)
    im = Image.fromarray(g, 'RGBA').resize((int(W_ * cell), int(H_ * cell)), Image.NEAREST)
    hh = pixel_heart(cell * 0.85, True)
    im.alpha_composite(hh, (int((im.width - hh.width) / 2), int(6.8 * cell - hh.height / 2)))
    return im


def tri_img(L, ang, k=1.0):
    """惊讶强调线的一根（一年秋 f400-f405、旷野 f1028-f1040）：细长白色实心三角，黑描边约 3px，尖朝 ang 方向（度，0=朝右）。
    尖在贴图中心，返回 (贴图, 无)。"""
    R = int(L * 1.15) + 6
    def fn(d, im, s):
        c = R * s; a = math.radians(ang); u = (math.cos(a), math.sin(a)); v = (-u[1], u[0])
        Ls, bw = L * s, 0.21 * L * s
        pts = [(c, c), (c - u[0] * Ls + v[0] * bw, c - u[1] * Ls + v[1] * bw), (c - u[0] * Ls - v[0] * bw, c - u[1] * Ls - v[1] * bw)]
        _poly_stroke(d, pts, (250, 250, 250, 255), (12, 12, 12, 255), 3.2 / U0 * L / (110 / U0) * s * k)
    return props._ss(fn, 2 * R, 2 * R, 3)


def drop_img(r, ang):
    """汗滴（甜啦啦 4.11 / 一年秋 4.7）：圆头带尖的泪滴（x = cos t、y = sin t · sin(t/2)，尖在 +x），
    浅蓝 (150,200,240) 约 75% 不透明，深蓝描边 (60,125,205)；尖朝 ang（度）。r = 圆头半径。"""
    R = int(r * 2.4) + 4
    def fn(d, im, s):
        c = R * s; a = math.radians(ang); L = 1.9 * r * s
        pts = []
        for t in np.linspace(0, 2 * math.pi, 72):
            x, y = math.cos(t), math.sin(t) * math.sin(t / 2) ** 1.3
            x, y = (x * L / 2) + L * 0.05, y * r * s * 1.05
            pts.append((c + x * math.cos(a) - y * math.sin(a), c + x * math.sin(a) + y * math.cos(a)))
        d.polygon(pts, fill=(150, 200, 240, 190))
        d.line(pts + [pts[0]], fill=(60, 125, 205, 235), width=max(2, int(max(1.5 * s, 0.1 * r * s))), joint='curve')
    return props._ss(fn, 2 * R, 2 * R, 3)


def flower_img(D, seed, tail_ang=90.0):
    """小花冠的一朵（一年秋 f468 起，放大对照）：白色实心「云朵花」——4-5 个圆瓣围成的花头 + 一根朝头的细长尖茎，
    整体黑描边约 0.08 花头直径；D = 花头直径，tail_ang = 茎指向（度）。"""
    rng = np.random.default_rng(seed)
    R = int(D * 1.5) + 4
    lobes = int(rng.integers(4, 6))
    def fn(d, im, s):
        c = R * s; rr = D * s / 2; a = math.radians(tail_ang)
        hx, hy = c - math.cos(a) * rr * 0.35, c - math.sin(a) * rr * 0.35        # 花头整体往茎的反方向挪，茎露得长
        circ = [(hx, hy, rr * 0.5)]
        for i in range(lobes):
            t = a + math.pi + (i - (lobes - 1) / 2) * (2 * math.pi * 0.8 / lobes) + rng.uniform(-0.12, 0.12)
            circ.append((hx + math.cos(t) * rr * 0.52, hy + math.sin(t) * rr * 0.52, rr * rng.uniform(0.36, 0.46)))
        tip = (c + math.cos(a) * rr * 1.25, c + math.sin(a) * rr * 1.25)
        bw = rr * 0.2; v = (-math.sin(a), math.cos(a))
        stem = [tip, (hx + v[0] * bw, hy + v[1] * bw), (hx - v[0] * bw, hy - v[1] * bw)]
        ol = max(1.2 * s, 0.08 * D * s)
        for x, y, r_ in circ: d.ellipse([x - r_ - ol, y - r_ - ol, x + r_ + ol, y + r_ + ol], fill=(12, 12, 12, 255))
        d.polygon(stem, fill=(12, 12, 12, 255)); d.line(stem + [stem[0]], fill=(12, 12, 12, 255), width=int(2 * ol), joint='curve')
        d.polygon(stem, fill=(250, 250, 250, 255))
        for x, y, r_ in circ: d.ellipse([x - r_, y - r_, x + r_, y + r_], fill=(250, 250, 250, 255))
    return props._ss(fn, 2 * R, 2 * R, 3)


def _bez(p0, p1, p2, n=24):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.array(p0) + 2 * (1 - t) * t * np.array(p1) + t * t * np.array(p2)


def thought_img(D, seed, lw):
    """思绪乱麻团（07 第 4 节 6）：白色细线（2-3px）绕成一团乱线，整体近圆；每次换 seed 重画就是 boil 抖动。D = 团的直径。"""
    rng = np.random.default_rng(seed)
    R = int(D * 0.62) + 4
    def fn(d, im, s):
        c = R * s; r0 = D * s / 2
        pts = []
        n_loops = 7
        for i in range(n_loops):                        # 7 个大小不一的椭圆圈首尾相连，圈心在团内随机游走
            cx, cy = c + rng.uniform(-0.38, 0.38) * r0, c + rng.uniform(-0.3, 0.3) * r0
            rx, ry = r0 * rng.uniform(0.35, 0.62), r0 * rng.uniform(0.3, 0.55)
            a0 = rng.uniform(0, 2 * math.pi); tilt = rng.uniform(0, math.pi)
            for t in np.linspace(a0, a0 + 2 * math.pi * rng.uniform(0.9, 1.3), 40):
                x, y = rx * math.cos(t), ry * math.sin(t)
                px_, py_ = cx + x * math.cos(tilt) - y * math.sin(tilt), cy + x * math.sin(tilt) + y * math.cos(tilt)
                q = math.hypot(px_ - c, (py_ - c) * 1.15)
                if q > r0: px_, py_ = c + (px_ - c) * r0 / q, c + (py_ - c) * r0 / q    # 收在团的外轮廓里
                pts.append((px_, py_))
        pts = np.array(pts)
        k = np.ones(5) / 5
        sm = np.stack([np.convolve(np.pad(pts[:, j], 2, mode='edge'), k, 'valid') for j in range(2)], 1)
        d.line([tuple(p) for p in sm], fill=(250, 250, 250, 255), width=max(1, int(lw * s)), joint='curve')
    return props._ss(fn, 2 * R, 2 * R, 3)


def dizzy_img(Wd, seed, lw):
    """晕眩烟圈（甜啦啦 4.13，f469-f489 放大对照）：扁平椭圆环宽 Wd、高约 0.27 Wd，白色细线约 2px；
    环上左上、右上、右下、左下 4 团卷云小烟团（3-4 个圆鼓包的外轮廓），烟团之间用环线连起来，左右两端各多一道平行弧，
    上下正中各一组「=」短横；每 2 帧换 seed 重画（boil）。"""
    rng = np.random.default_rng(seed)
    Hd = Wd * 0.27
    W_, H_ = int(Wd * 1.1), int(Hd * 1.7)
    k = 3
    def fn(d, im, s):
        cx, cy = im.size[0] / 2, im.size[1] / 2; rx, ry = Wd * s * 0.45, Hd * s * 0.42
        L = max(1, int(lw * s)); col = (250, 250, 250, 255)
        def ell(t, f=1.0): return (cx + rx * f * math.cos(t), cy + ry * f * math.sin(t))
        jt = lambda: rng.uniform(-0.05, 0.05)
        puffs = [math.radians(a) for a in (-125, -55, 55, 125)]
        segs = [(-55, 55), (55, 125), (125, 235), (235, 305)]               # 右端、下、左端、上：烟团之间的环线
        for i, (a0, a1) in enumerate(segs):
            ts = np.radians(np.linspace(a0 + 14, a1 - 14, 20)) + jt()
            f = 1 + rng.uniform(-0.04, 0.04)
            d.line([ell(t, f) for t in ts], fill=col, width=L, joint='curve')
            if i in (0, 2):                                                  # 两端多一道平行弧
                ts2 = np.radians(np.linspace(a0 + 30, a1 - 30, 14)) + jt()
                d.line([ell(t, 1.14) for t in ts2], fill=col, width=L, joint='curve')
        for t0 in (math.radians(-90), math.radians(90)):                    # 上下正中「=」
            for o in (-0.1, 0.1):
                p, q = ell(t0 - 0.12 + jt()), ell(t0 + 0.12 + jt())
                d.line([(p[0], p[1] + o * ry * 2), (q[0], q[1] + o * ry * 2)], fill=col, width=L)
        m = Image.new('L', im.size, 0); dm = ImageDraw.Draw(m)
        for t in puffs:                                                      # 烟团：几个圆的并集只描外轮廓
            px_, py_ = ell(t + jt())
            for i in range(int(rng.integers(3, 5))):
                a = rng.uniform(0, 2 * math.pi); rr = Wd * s * rng.uniform(0.03, 0.045)
                ox, oy = math.cos(a) * Wd * s * 0.03, math.sin(a) * Wd * s * 0.022
                dm.ellipse([px_ + ox - rr, py_ + oy - rr, px_ + ox + rr, py_ + oy + rr], fill=255)
        ma = np.array(m)
        ring = cv2.dilate(ma, np.ones((L + 1, L + 1), np.uint8)) & ~ma
        hole = Image.fromarray((ma > 0).astype(np.uint8) * 255)
        im.paste((0, 0, 0, 0), (0, 0), hole)                                 # 烟团里面挖空，环线不穿过烟团
        im.paste(col, (0, 0), Image.fromarray(ring))
    return props._ss(fn, W_, H_, k)


def star_img(D):
    """白色小四角星（晕眩烟圈中心那颗）。"""
    def fn(d, im, s):
        c = D * s / 2; r = D * s / 2; q = r * 0.28
        pts = []
        for i in range(8):
            a = -math.pi / 2 + i * math.pi / 4; rr = r if i % 2 == 0 else q
            pts.append((c + math.cos(a) * rr, c + math.sin(a) * rr))
        d.polygon(pts, fill=(250, 250, 250, 255))
    return props._ss(fn, max(4, int(D)), max(4, int(D)), 3)


def brush_sprite(ch, hpx, font, seed, W):
    """踢出的毛笔字（甜啦啦 4.9）：sweet.brush_mask 的白色笔画 + 黑描边（每侧约 0.9% 画宽，和 A4 同一画法）。"""
    m = brush_mask(ch, (hpx * 0.92, hpx), font, seed=seed).astype(np.float32)
    k = 2 * max(1, round(0.009 * W * hpx / (120 / U0 * W))) + 1
    pad = k + 2
    a = np.pad(m, pad)
    st = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    st = cv2.morphologyEx(st, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k | 1, k | 1)))
    st = cv2.GaussianBlur(st, (0, 0), 0.6) / 255; wa = a / 255
    out = np.zeros(a.shape + (4,), np.float32)
    out[..., :3] = 12; out[..., :3] = out[..., :3] * (1 - wa[..., None]) + 245 * wa[..., None]
    out[..., 3] = np.maximum(st, wa) * 255
    return Image.fromarray(out.clip(0, 255).astype(np.uint8), 'RGBA')


# ======================================================================
# 轨道
# ======================================================================

class _Emote(Track):
    """头顶情绪符号轨道（D10、D11 共用）。spec：kind（可选，指定符号）、style（问号 red）、text（踢出的字）。"""
    LABELS, CODE, ZHNAME, ANIMAL = PEOPLE, 'D10', '人', False

    def __init__(self, spec, env):
        super().__init__(spec, env)
        sl = env['tpl'].get('slots') or []
        idx = [i for i, s in enumerate(sl) if s['t1'] > self.t0 + 1e-3 and s['t0'] < self.t1 - 1e-3]
        nrel = max(1, len(idx))
        self.NEEDS = {r: {'subject': {'labels': list(self.LABELS)}} for r in range(nrel)}
        self.U = self.w / U0
        self.st, self.kind, self.why = {}, None, ''
        self.text = self._lyric_chars(spec, env)
        # 一年秋开场 A5 已经在这一镜画了红闪 + 生气符号，模板里同一处的 D11「气炸符号」不再重复画
        hook = dict(env['tpl'].get('hook') or {}, **(env['plan'].get('hook') or {}))
        self.dup = hook.get('type') == 'A5' and _note_kind(spec) == 'hit' and not spec.get('kind')
        if self.dup: self.NEEDS = {}

    def _lyric_chars(self, spec, env):
        if spec.get('text'): return [c for c in spec['text'] if not c.isspace()]
        out = []
        for t0, t1, line in env['tpl'].get('lyrics') or []:
            cs = [c for c in line if not c.isspace()]
            for i, c in enumerate(cs):
                tc = t0 + (i + 0.5) / len(cs) * (t1 - t0)          # 逐字时间按整句均分估
                if self.t0 - 0.15 <= tc <= self.t1: out.append(c)
        return out

    def log(self, msg): print(f'包装 {self.CODE} {self.ZHNAME}：{msg}', flush=True)

    def _sz(self, key, hs):
        f, h0 = SIZE[key]
        return f * self.w * float(np.clip(hs / (h0 * self.w), SIZE_MIN.get(key, 0.7), 1.4))

    def slot_ready(self, ctx, rel):
        if self.dup:
            if rel == 0: self.log('这一镜的生气符号由开场 A5（橘子砸中）画，不重复画')
            return
        k0 = max(0, min(ctx.n - 1, int(round((max(self.t0, ctx.s['t0']) - ctx.s['t0']) * FPS))))
        k1 = max(k0 + 1, min(ctx.n, int(round((min(self.t1, ctx.s['t1']) - ctx.s['t0']) * FPS))))
        if rel > 0 and self.kind is None: return
        st = _analyze(ctx, k0, k1, self.LABELS, want_hand=self.ANIMAL)
        if isinstance(st, str):
            if rel == 0: self.log(f'{st}，这一镜不画')
            return
        st['k0'], st['j0'] = k0, int(round((ctx.s['t0'] + k0 / FPS - self.t0) * FPS))
        self.st[rel] = st
        if rel == 0:
            self.kind, self.why = _choose(self.spec, st, self.ANIMAL, bool(self.text))
            if self.kind is None:
                self.log(f'{st["src"]}；{self.why}；没有说得通的符号，不画'); return
            self.log(f'{st["src"]}；{self.why} → {ZH.get(self.kind, self.kind)}')
            self._prep(ctx, st)

    def _prep(self, ctx, st):
        kd = self.kind
        if kd == 'hit':
            kh = st['jerk'] if st['jerk'] is not None else min(4, st['n'] - 1)
            st['hit'] = kh
            if fx.red_hit(ctx, st['k0'] + kh, dict(frames=5)) is False: self.log('红闪：蒙版缺帧，只画生气符号')
        if kd == 'kick':
            ev, used = [], 0
            for p in st['peaks']:
                if used >= len(self.text): break
                if ev and p - ev[-1][0] < 3: continue
                ev.append((p, st['legpt'][p], self.text[used])); used += 1
            vx = np.median([v[0] for v in st['vel'][1:]]) if st['n'] > 1 else 0.0
            st['kick_dir'] = -1.0 if vx > 0 else 1.0                 # 往身后踢
            font = _pick_font(''.join(c for _, _, c in ev) or '的')
            st['kicks'] = [(p, pt, brush_sprite(c, SIZE['kick'][0] * self.w * (1.0 if i % 2 == 0 else 0.5), font, i, self.w))
                           for i, (p, pt, c) in enumerate(ev)]
            self.log(f'踢出 {"".join(c for _, _, c in ev)}（蹬地帧 {[p for p, _, _ in ev]}）')

    # ---------- 每帧 ----------
    def draw(self, ctx, rel, k, t, top, behind):
        st = self.st.get(rel)
        if st is None or self.kind is None: return
        i = k - st['k0']
        if not 0 <= i < st['n']: return
        j = int(round((t - self.t0) * FPS))              # 轨道开始后第几帧（跨镜头位连续）
        hx, hy, hs = st['head'][i]
        (self._d_ov if self.kind.startswith('ov_') else getattr(self, '_d_' + self.kind))(ctx, rel, st, i, j, hx, hy, hs, top)

    def _d_ov(self, ctx, rel, st, i, j, hx, hy, hs, top):
        """第二批 ODD 原片的手绘符号（放射线、光环星星、乱麻团、问号……，overlays 的 d_* 画法，自带抖动），按头的大小缩放、放在头顶。"""
        import overlays as ov
        k = float(np.clip(hs / (0.15 * self.w), 0.75, 1.4)) * self.w / 1080
        kw = {}
        if self.kind == 'ov_handwrite_word':        # 手写字：写主体是什么，颜色取主体本身的颜色（原片紫花写紫色「花」）
            if not hasattr(self, '_hw'):
                src = str(st.get('src', ''))
                word = self.spec.get('text') or next((v for kk, v in (('猫', '猫'), ('cat', '猫'), ('狗', '狗'), ('dog', '狗'), ('鸟', '鸟'), ('bird', '鸟'))
                                                      if kk in src), '我')
                m = st['masks'][0] if st.get('masks') else None
                fr = ctx.frames[st['k0']]
                px = fr[m > 0.5] if m is not None and m.shape[:2] == fr.shape[:2] and (m > 0.5).any() else fr.reshape(-1, 3)
                hsv = cv2.cvtColor(np.uint8([[np.median(px, axis=0)]]), cv2.COLOR_RGB2HSV)[0, 0].astype(int)
                hsv[1] = max(hsv[1], 150); hsv[2] = max(hsv[2], 200)          # 主体颜色提饱和提亮，写在画面上看得清
                col = cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2RGB)[0, 0]
                self._hw = dict(text=word, color=(int(col[0]), int(col[1]), int(col[2]), 255))
            kw = self._hw
        img, anc = ov.doodle(self.kind[3:], j / FPS, scale=k, **kw)
        x, y = self._above(hx, hy, hs, img.height, 0.05)
        paste(top, img, (x, y), 0)

    def _above(self, hx, hy, hs, sz, dy=0.15):
        """符号放在头顶上方：中心 = 头顶再往上 dy 头宽 + 半个符号；出画就往回收。"""
        x = float(np.clip(hx, sz / 2 + 0.02 * self.w, self.w - sz / 2 - 0.02 * self.w))
        y = float(max(hy - 0.5 * hs - dy * hs - sz / 2, sz / 2 + 0.02 * self.h))
        return x, y

    # 问号：一年秋白色乱转（每帧转 60-90°）→ 最后 8 帧边转边放大到 2.25 倍、转正、轻微浮动；红色款（旷野）前 11 帧笔画扭动后定型
    def _d_question(self, ctx, rel, st, i, j, hx, hy, hs, top):
        style = self.spec.get('style') or ('red' if '红' in (self.spec.get('note') or '') else ('pop' if not self.ANIMAL else 'white'))
        total = int(round((self.t1 - self.t0) * FPS))
        if style == 'white':
            H0 = self._sz('question', hs)
            nspin = max(4, total - 12) if len(self.NEEDS) == 1 else None
            if nspin is None:                            # 跨镜头：第一镜一直转，第二镜开头 2 帧后 6 帧转正放大（原片 f368-f374）
                nspin = st['j0'] + 2 if rel >= 1 else 10 ** 6
            rng = np.random.default_rng(j * 13 + 5)
            if j < nspin:
                ang = (sum(np.random.default_rng(q * 13 + 5).uniform(60, 90) for q in range(j))) % 360
                H = H0
            else:
                u = min(1.0, (j - nspin) / 6)
                a_end = sum(np.random.default_rng(q * 13 + 5).uniform(60, 90) for q in range(nspin)) % 360
                ang = (a_end + (360 - a_end) * ease_out(u, 2)) % 360 if u < 1 else 0.0
                H = H0 * (1 + 1.25 * ease_out(min(1.0, (j - nspin) / 8), 2))
            img = question_img(int(H), 'white')
            x, y = self._above(hx, hy, hs, H, 0.1)
            if j >= nspin + 8: y += 3 * self.U * math.sin((j - nspin) * 0.9)
            paste(top, img, (x, y), ang)
        elif style == 'red':
            H = self._sz('question_red', hs)
            img = question_img(int(H), 'red')
            if j < 11:                                   # 扭动：每帧换一种平滑扭曲，幅度逐渐变小
                a = np.array(img); hh, ww = a.shape[:2]
                rng = np.random.default_rng(j // 1 + 3)
                yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
                amp = 0.18 * ww * (1 - j / 11)
                ph = rng.uniform(0, 6.28, 2)
                mx = xx + amp * np.sin(yy / hh * rng.uniform(4, 8) + ph[0]); my = yy + amp * 0.6 * np.sin(xx / ww * 5 + ph[1])
                pad = int(amp) + 2
                a = cv2.remap(np.pad(a, ((pad, pad), (pad, pad), (0, 0))), (mx + pad).astype(np.float32), (my + pad).astype(np.float32), cv2.INTER_LINEAR)
                img = Image.fromarray(a, 'RGBA')
                sc = 0.45 + 0.55 * ease_out(min(1, j / 3))
            else:
                sc = 1.0
            x, y = self._above(hx, hy, hs, H, 0.9)
            rng = np.random.default_rng(j)
            paste(top, img, (x + rng.uniform(-1.5, 1.5) * self.U, y + rng.uniform(-1.5, 1.5) * self.U), sx=sc, sy=sc)
        else:                                            # 07：白色粗问号 + 深色投影，由小弹大，之后轻微晃
            H = self._sz('question_pop', hs)
            sc = [0.3, 0.75, 1.12, 1.0][j] if j < 4 else 1.0
            img, pad = props.drop_shadow(question_img(int(H), 'white'), blur=max(2, int(4 * self.U)), offset=(int(5 * self.U), int(6 * self.U)), opacity=0.55)
            x, y = self._above(hx + 0.35 * hs, hy, hs, H, 0.05)
            paste(top, img, (x, y), 6 * math.sin(j * 0.45), sx=sc, sy=sc)

    # 睡觉 Z（甜啦啦 f246-f262）：头右上冒出，2 帧 40% 灰 → 60% → 第 4 帧不透明；16 帧漂 (+60,-130)px、50→75px、摆 ±5°；第 16 帧原地再冒小灰 z
    def _d_zzz(self, ctx, rel, st, i, j, hx, hy, hs, top):
        Z1 = self._sz('zzz', hs); sc = Z1 / 75
        ox, oy = hx + 0.35 * hs, hy - 0.45 * hs
        ox = float(np.clip(ox, 0.08 * self.w, 0.85 * self.w)); oy = max(oy, 0.2 * self.h)
        for c0 in range(0, j + 1, 16):
            q = j - c0
            first = c0 == 0
            u = min(1.0, q / 16)
            al = (0.4 if q < 2 else 0.6 if q < 4 else 1.0) if first else min(0.45, 0.25 + 0.05 * q)
            size = (50 + 25 * ease_out(u, 2)) * sc * (1.0 if first else 0.8)
            x = ox + 60 * sc * ease_out(u, 1.6) * (1 if first else 0.5) - (0 if first else 25 * sc); y = oy - 130 * sc * ease_out(u, 1.6) * (1 if first else 0.5)
            img = z_img(int(size), alpha=al if first else 1.0, gray=not first or q < 2)
            if not first: img.putalpha(img.split()[3].point(lambda v: int(v * al)))
            paste(top, img, (x, y), 5 * math.sin(q * 0.5))

    # 晕眩烟圈（甜啦啦 f469-f489）：头顶，宽 21% 画宽，每 2 帧重画；中心小四角星每 2 帧换位置和大小
    def _d_dizzy(self, ctx, rel, st, i, j, hx, hy, hs, top):
        if rel == 0 and st['stop'] is not None and not self.spec.get('kind'):
            if i < st['stop']: return                    # 急停那一帧才晕
            j = i - st['stop']
        Wd = self._sz('dizzy', hs)
        img = dizzy_img(Wd, seed=j // 2, lw=2.2 * self.U)
        x, y = self._above(hx, hy, hs, Wd * 0.27, -0.15)
        x = float(np.clip(hx, 0.5 * Wd + 0.01 * self.w, self.w - 0.5 * Wd - 0.01 * self.w))    # 按环宽收回画面
        y += 0.12 * hs
        paste(top, img, (x, y))
        rng = np.random.default_rng(j // 2 + 77)
        for q in range(2):
            D = 16 * self.U * rng.uniform(0.7, 1.3)
            paste(top, star_img(D), (x + rng.uniform(-0.25, 0.25) * Wd, y + (rng.uniform(-0.55, -0.35) if q == 0 else rng.uniform(0.3, 0.6)) * Wd * 0.27))

    # 像素爱心血条（甜啦啦 f170-f199）：头顶上方 60px，3 颗心 64×58、间距 95px；第 2、10、17 帧逐颗点亮（瞬间换色）；
    # 窗口够长（≥ 24 帧）时第 19 帧起右上方再滑进一个像素对话气泡（中间红心）
    def _d_hearts(self, ctx, rel, st, i, j, hx, hy, hs, top):
        Hh = self._sz('hearts', hs); cell = Hh / 10; gap = Hh * 95 / 64
        y = hy - 0.5 * hs - 60 / 64 * Hh * 0.6 - Hh * 0.45
        y = max(y, 0.6 * Hh + 0.01 * self.h)
        x = float(np.clip(hx, gap + Hh / 2, self.w - gap - Hh / 2))
        for q, lit_at in enumerate((2, 10, 17)):
            paste(top, pixel_heart(cell, j >= lit_at), (x + (q - 1) * gap, y))
        total = int(round((self.t1 - self.t0) * FPS))
        if total >= 24 and j >= 19:
            b = pixel_bubble(cell * 0.68)
            u = ease_out(min(1, (j - 19) / 4))
            paste(top, b, (x + 1.6 * gap, y - 0.2 * Hh - (1 - u) * 0.15 * self.h), anchor=(0.2, 1.0))

    # 受击红闪 + 3 个生气符号（一年秋 f36-f55，autumn.ANGER 排布）：红闪在 slot_ready 已改底片，符号砸中后 4、6、9 帧冒出
    def _d_hit(self, ctx, rel, st, i, j, hx, hy, hs, top):
        kh = st.get('hit', 0)
        sc = float(np.clip(hs / (SIZE['anger'][1] * self.w), 0.7, 1.4))
        tx, ty = hx - 0.35 * hs, hy - 0.45 * hs
        for dx, dy, dm, start, a0 in ANGER:
            q = i - kh - start
            if q < 0: continue
            rng = np.random.default_rng(i * 7 + start)
            dmax = dm * self.w * sc
            if q < 2:
                d0 = min(0.6 * dmax, 0.045 * self.w); d, a = d0 + (dmax - d0) * ease_out(q / 2), a0
            else:
                d, a = dmax * rng.uniform(0.9, 1.1), a0 + rng.uniform(-12, 12)
            cx = float(np.clip(tx + dx * self.w * sc, d / 2 + 0.01 * self.w, self.w - d / 2 - 0.01 * self.w))
            cy = max(ty + dy * self.h * sc, d / 2 + 0.02 * self.h)
            paste(top, anger_mark(max(8, int(d)), a), (cx, cy))

    def _side(self, st, i, hx):
        """头哪一边空：主体蒙版在头左右两侧的占比，少的那边放符号。"""
        mb = st['masks'][i]; ds = 4; c = int(hx / ds)
        left, right = mb[:, :max(1, c)].sum(), mb[:, c:].sum()
        if hx < 0.25 * self.w: return 1.0
        if hx > 0.75 * self.w: return -1.0
        return 1.0 if right <= left else -1.0

    # 惊讶强调线（一年秋 f400-f405）：头侧 3 根白三角、尖朝嘴；长边 40 → 110（第 2 帧）→ 50px（第 5 帧）回弹后保持，逐帧 1-2px 抖
    def _d_emph(self, ctx, rel, st, i, j, hx, hy, hs, top):
        Lmax = self._sz('emph', hs)
        u = [0.36, 0.7, 1.0, 0.75, 0.55, 0.46][j] if j < 6 else 0.46
        side = st.setdefault('side', self._side(st, 0, hx))
        mx, my = hx + side * 0.45 * hs, hy + 0.2 * hs                           # 嘴边
        rng = np.random.default_rng(j * 3 + 1)
        for q, (da, lf, dist) in enumerate(((-38, 0.8, 0.55), (0, 1.0, 0.5), (38, 0.85, 0.55))):
            base = 0 if side > 0 else 180
            a = math.radians(base + da * side)
            L = Lmax * u * lf / 0.46 * 0.46 if j >= 6 else Lmax * u * lf
            tipd = dist * hs * 0.35 + 0.15 * Lmax
            tx, ty = mx + math.cos(a) * tipd, my + math.sin(a) * tipd
            img = tri_img(L, math.degrees(a) + 180)
            paste(top, img, (tx + rng.uniform(-1.5, 1.5) * self.U, ty + rng.uniform(-1.5, 1.5) * self.U))

    # 汗滴飞溅（甜啦啦 4.11 / 一年秋 4.7）：头周围 4-6 颗，每 2 帧换一次位置（一顿一顿），每帧外飞 10-20px，飞约 8 帧淡出，循环补新
    def _d_sweat(self, ctx, rel, st, i, j, hx, hy, hs, top):
        smax = self._sz('sweat', hs); sc = smax / 60
        jj = j - j % 2
        for p in range(8):
            born = p * 2 - 8                              # 第一帧画面里就有正在飞的汗滴
            age = (jj - born) % 16
            if age > 9: continue
            cyc = (jj - born) // 16
            rng = np.random.default_rng(p * 101 + cyc * 7)
            ang = rng.uniform(-170, -10) if rng.random() < 0.8 else rng.uniform(-200, 20)
            r_ = rng.uniform(20, 60) * sc / 2.2
            v = rng.uniform(10, 20) * sc
            d0 = 0.55 * hs + age * v * 1.4
            x = hx + math.cos(math.radians(ang)) * d0; y = hy + math.sin(math.radians(ang)) * d0 * 0.9
            img = drop_img(r_, ang + 180)
            al = 1.0 if age < 5 else max(0.0, 1 - (age - 5) / 4)
            paste(top, img, (x, y), alpha=al)

    # 白色小花冠（一年秋 f468 起）：头顶一道弧上 5-6 朵小花（尾巴朝头），中间夹黑短线和小黑点；每 2 帧弹出一朵，之后每 2 帧轻抖。
    # 弧贴着头的轮廓外沿：横半径 = 半个头宽 + 0.6 朵花，竖半径 = 0.62 头宽 + 0.6 朵花（头比脸高，头顶在脸心上方约 0.6 头宽）；
    # 头顶到画面上沿放不下时把弧压扁、花落在头发上，整圈留在画面里
    def _d_flowers(self, ctx, rel, st, i, j, hx, hy, hs, top):
        D = self._sz('flowers', hs)
        n = 6 if hs > 0.2 * self.w else 5
        cy = hy - 0.05 * hs
        Rx = 0.5 * hs + 0.6 * D
        Ry = max(0.0, float(np.clip(0.62 * hs + 0.6 * D, 0.35 * hs, cy - 0.75 * D)))
        hx = float(np.clip(hx, Rx * 0.87 + 0.75 * D, self.w - Rx * 0.87 - 0.75 * D))
        draw = ImageDraw.Draw(top)
        for q in range(n):
            a = math.radians(-150 + q * 120 / (n - 1))
            age = j - 2 * q
            if age < 0: continue
            pop = [0.4, 0.85, 1.15, 1.0][age] if age < 4 else 1.0
            rng = np.random.default_rng(q * 17 + (j // 2) * 3)
            x, y = hx + math.cos(a) * Rx, cy + math.sin(a) * Ry
            img = flower_img(D, seed=q * 5 + 1, tail_ang=math.degrees(a) + 180)
            paste(top, img, (x + rng.uniform(-1, 1) * self.U, y + rng.uniform(-1, 1) * self.U), rng.uniform(-4, 4), sx=pop, sy=pop)
            if q < n - 1 and age >= 2:                   # 两朵之间：一对黑短线或一个小黑点
                b = a + math.radians(60 / (n - 1))
                bx, by = hx + math.cos(b) * Rx * 1.02, cy + math.sin(b) * Ry * 1.02
                lw = max(1, int(2.2 * self.U))
                if q % 2 == 0:
                    for o in (-1, 1):
                        ox, oy = -math.sin(b) * o * 3 * self.U, math.cos(b) * o * 3 * self.U
                        draw.line([(bx + ox - math.cos(b) * 6 * self.U, by + oy - math.sin(b) * 6 * self.U),
                                   (bx + ox + math.cos(b) * 6 * self.U, by + oy + math.sin(b) * 6 * self.U)], fill=(15, 15, 15, 255), width=lw)
                else:
                    rr = 3 * self.U; draw.ellipse([bx - rr, by - rr, bx + rr, by + rr], fill=(15, 15, 15, 255))

    # 思绪乱麻团（07）：头顶上方一团白细线乱圈，下面 3 个递减小白点连到头；每 2 帧重画（boil）
    def _d_thought(self, ctx, rel, st, i, j, hx, hy, hs, top):
        D = self._sz('thought', hs)
        x, y = self._above(hx + 0.25 * hs, hy, hs, D, 0.6)
        paste(top, thought_img(D, seed=j // 2 + 11, lw=2.6 * self.U), (x, y))
        draw = ImageDraw.Draw(top)
        x0, y0 = hx + 0.1 * hs, hy - 0.55 * hs
        x1, y1 = x - 0.05 * D, y + 0.55 * D
        for q, f in enumerate((0.25, 0.5, 0.75)):
            r = (2.5 + 1.5 * q) * self.U * float(np.clip(hs / (0.05 * self.w), 0.8, 1.6))
            px_, py_ = x0 + (x1 - x0) * f, y0 + (y1 - y0) * f
            draw.ellipse([px_ - r, py_ - r, px_ + r, py_ + r], fill=(250, 250, 250, 255))

    # 踢出歌词字（甜啦啦 f368-f388）：每蹬一下后腿，脚下出生一个毛笔字，4 帧内 0.15 → 0.65 → 1.0 倍，每帧横飞 70-130px（越飞越快）、上 20-30px，往身后飞出画
    def _d_kick(self, ctx, rel, st, i, j, hx, hy, hs, top):
        dirx = st['kick_dir']
        for p, pt, spr in st['kicks']:
            q = i - p
            if q < 0 or pt is None: continue
            sc = [0.15, 0.65, 1.0][q] if q < 3 else 1.0
            dx = sum(70 + 20 * m for m in range(q)) * self.U
            dy = -25 * q * self.U
            mb = st['masks'][min(p, st['n'] - 1)]; ys_, xs_ = np.nonzero(mb)
            if len(ys_):                                 # 脚：蒙版最下面 15% 里靠身后那一侧
                lo = ys_ >= ys_.max() - 0.15 * (np.ptp(ys_) + 1)
                fx0 = (xs_[lo].min() if dirx < 0 else xs_[lo].max()) * 4.0; fy0 = ys_.max() * 4.0
            else:
                fx0, fy0 = pt
            fy0 = min(fy0, self.h - 0.6 * spr.height)
            d_ = dirx
            if (d_ < 0 and fx0 < 0.3 * self.w) or (d_ > 0 and fx0 > 0.7 * self.w): d_ = -d_     # 身后就是画面边：往有空的那边踢，不然字一出生就出画
            x = fx0 + d_ * dx; y = fy0 + dy
            if x < -spr.width or x > self.w + spr.width: continue
            paste(top, spr, (x, y), sx=sc, sy=sc)


class PersonEmote(_Emote):
    LABELS, CODE, ZHNAME, ANIMAL = PEOPLE + ['dog', 'cat'], 'D10', '人', False


class AnimalEmote(_Emote):
    LABELS, CODE, ZHNAME, ANIMAL = ANIMALS, 'D11', '动物', True


REGISTRY = {'D10': PersonEmote, 'D11': AnimalEmote}
NAMES = {'D10': '人物情绪符号', 'D11': '动物情绪符号'}

"""第 5 步的素材索引：给每段素材做一次便宜的逐时刻识别，缓存起来，供编排器（orchestrate.py）反复查询。

用法：python3 index_footage.py <工作目录> [--fps 3] [--only C12,C34] [--jobs 6] [--force]
产出：<工作目录>/index/<素材id>.json；已存在且素材没变（素材路径 + 修改时间 + 参数）就跳过。
编排器用 load_index(work) 读全部索引，build(work) 补建缺的。

坐标：这段素材按默认裁切 crop=[0.5,0.45]、zoom=1.0 得到的 3:4 画面里的 0-1 归一化坐标（和 render.crop_box 同一裁法）。
速度单位：画宽/秒（和帧率无关）。

怎么算（全是代码算，不跑 SAM，不调用任何生成服务）：
  1 解码：用 ingest 生成的 10fps 代理视频（短边 360、已转 SDR），裁成 3:4、缩到 360×480；没有代理时从原片按同样裁法抽帧。
  2 光流（10fps，180×240 灰度）：每帧求全画面光流，中位数 = 镜头运动（cam），去掉镜头运动后的 90 分位 = 画面内局部运动（act）；
    另存一张 32×24 的粗网格残差光流，用来量「某个框里的东西相对地面动得多快」。
  3 检测（--fps，默认 3fps）：开放词表 YOLO-World 全词表跑一遍；
    小物体（瓶子、球、罐子、玩具……）出现的时间段（挨着人或动物时前后各 1.5 秒）再按 10fps 用小物体 + 人 / 动物词表补检一遍（先预筛再精看，和 wild.find_kick_window 同一思路）。
  4 轨迹：相邻检测按 IoU / 中心距离串起来（同义类别互通：瓶子 / 罐子 / 球常被认混，杯子一家，猫狗互认）。
  5 事件（时间精确到 0.1 秒，用 10fps 粗网格光流细化）：
     accelerate 小物体相对地面突然加速（被踢、被拱、被扔）；with = 当时挨着它的人 / 动物
     hit        有人 / 手 / 动物贴着一个物体，物体那一块的局部运动冲上去又急刹（捶、拍、撞）；with = 打它的人 / 动物
     stop       人 / 动物从快速移动突然停下（creatures 的急停判据）
     contact    小物体和人 / 动物从分开变成挨着
     enter/exit 从画面边上进来 / 从画面边上出去
  6 主体状态段：画面里最大最久的人 / 动物，按「身体相对地面的位移（体长/秒）」分 still / walk / run，挨着小物体又在动记 play。

输出格式（契约见任务说明「约定的接口」，这里额外多了几个字段，见文件末尾 load_index 的说明）。
"""
import argparse, hashlib, json, math, os, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_json, save_json, sdr_chain
import perceive

VERSION = 3                       # 算法改了就加 1，旧索引自动重建
CROP, ZOOM = (0.5, 0.45), 1.0     # 默认裁切（和 plan.py 默认一致）
W, H = 360, 480                   # 检测用小图（短边 360）
FW, FH = 180, 240                 # 光流用灰度图
GR, GC = 32, 24                   # 粗网格（行、列），一格 = 光流图 7.5 像素
FFPS = 10                         # 光流 / 精看帧率（代理视频就是 10fps）
CACHE = os.path.expanduser('~/.cache/odd-vlog/index')

# ---------------- 词表：各包装代码里实际用的词收齐 ----------------
LIVING = ['person', 'dog', 'cat', 'bird', 'duck', 'cow', 'sheep', 'horse']
BODY = ['face', 'hand', 'foot']
PROPS = ['ball', 'balloon', 'bottle', 'plastic bottle', 'can', 'toy', 'plush toy', 'fruit', 'cup', 'mug', 'box', 'shoe']
VOCAB = LIVING + BODY + [
    # 杯子 / 饮品 / 倒东西的器皿（D1 杯、D9 酒、A3 倒饮、D7 替身容器）
    'cup', 'mug', 'coffee cup', 'milk tea cup', 'paper cup', 'plastic cup', 'glass', 'wine glass',
    'bottle', 'plastic bottle', 'wine bottle', 'beer bottle', 'can', 'jar', 'pitcher', 'jug', 'teapot', 'kettle', 'bowl',
    # 圆盘（D 唱片）
    'plate', 'saucer', 'tray', 'coaster', 'vinyl record', 'record player', 'round table',
    # 小物体 / 玩具 / 食物
    'ball', 'balloon', 'toy', 'plush toy', 'statue', 'box', 'shoe', 'food', 'cake', 'ice cream', 'fruit', 'bread', 'flower',
    # 车（D2 车头眼）
    'car', 'taxi', 'bus', 'tram', 'train', 'truck', 'van', 'cable car', 'bicycle', 'motorcycle', 'boat', 'airplane',
    # 树 / 建筑 / 灯（D3 树眼、灯泡、藤蔓）
    'tree', 'tree trunk', 'plant', 'leaf', 'house', 'building', 'tower', 'bridge', 'window', 'door', 'pillar', 'bench', 'chair',
    'street lamp', 'lamp', 'lantern', 'light bulb', 'pendant light', 'ceiling light',
    # 牌子（A6 路牌、D 招牌）
    'traffic light', 'stop sign', 'street sign', 'road sign', 'shop sign', 'signboard', 'billboard', 'neon sign', 'poster',
    # 屏幕 / 镜子 / 画框（D7 替身）
    'phone', 'screen', 'laptop', 'tv', 'mirror', 'picture frame', 'painting',
    # 手持扁平物（D 卡片）
    'card', 'paper', 'ticket', 'book', 'magazine', 'bag', 'shopping bag', 'umbrella', 'hat', 'clock',
    # 地面 / 水面（A7 落叶地面、A 苏州水面）
    'road', 'sidewalk', 'floor', 'grass', 'water',
]
VOCAB = list(dict.fromkeys(VOCAB))
FINE_VOCAB = list(dict.fromkeys(PROPS + LIVING + ['hand']))

# 串轨迹时互通的类别（同组内不分类别）
GROUPS = [
    {'bottle', 'plastic bottle', 'can', 'ball', 'toy', 'plush toy', 'box', 'shoe', 'fruit', 'balloon'},
    {'cup', 'mug', 'coffee cup', 'milk tea cup', 'paper cup', 'plastic cup', 'glass', 'wine glass', 'jar'},
    {'dog', 'cat', 'cow', 'sheep', 'horse'},
    {'car', 'taxi', 'bus', 'tram', 'train', 'truck', 'van', 'cable car'},
    {'street sign', 'road sign', 'stop sign', 'shop sign', 'signboard', 'billboard', 'neon sign', 'poster'},
    {'phone', 'screen', 'laptop', 'tv'},
]
SMALL = GROUPS[0] | GROUPS[1]                    # 会被踢飞 / 拿起的小物体
ACTORS = set(LIVING) | {'hand', 'foot'}          # 能打、能踢、能拱的
STATIC = {'road', 'sidewalk', 'floor', 'grass', 'water', 'building', 'house', 'tower', 'bridge', 'window', 'door', 'tree', 'plant'}


def _group(label):
    for i, g in enumerate(GROUPS):
        if label in g: return i
    return label


def _area(b): return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _iou(a, b):
    i = _area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return i / max(1e-6, _area(a) + _area(b) - i)


def _near(a, b, pad=0.03):
    return not (a[2] < b[0] - pad or b[2] < a[0] - pad or a[3] < b[1] - pad or b[3] < a[1] - pad)


def _inside(a, b):
    """a 有多少比例落在 b 里。"""
    return _area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]) / max(1e-6, _area(a))


def _center(b): return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


# ---------------- 缓存键、路径 ----------------
def _src(clip):
    """解码源：有代理用代理（快 10 倍以上），没有用原片。返回 (路径, 宽, 高, hdr)。"""
    p = clip.get('proxy')
    if p and os.path.exists(p):
        cap = cv2.VideoCapture(p); w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
        if w and h and abs(w / h - clip['width'] / clip['height']) < 0.02: return p, w, h, False
    return clip['path'], clip['width'], clip['height'], clip.get('hdr', False)


def clip_key(clip, fps):
    st = os.stat(clip['path'])
    return hashlib.md5(json.dumps([VERSION, clip['path'], st.st_mtime, st.st_size, fps, CROP, ZOOM]).encode()).hexdigest()[:14]


def _crop(sw, sh):
    """和 render.crop_box 同一裁法（在解码源的分辨率上）。"""
    cw = min(sw, sh * 3 / 4) / max(ZOOM, 1.0); ch = cw * 4 / 3
    cx = min(max(CROP[0] * sw, cw / 2), sw - cw / 2); cy = min(max(CROP[1] * sh, ch / 2), sh - ch / 2)
    return int(cw) // 2 * 2, int(ch) // 2 * 2, int(cx - cw / 2), int(cy - ch / 2)


# ---------------- 第 1、2 步：解码 + 光流（每段素材一个进程） ----------------
def stage_decode(clip, fps, key):
    """解码 10fps 小图、算光流，写检测要用的图片。返回 dict（也缓存成 npz，重跑秒回）。"""
    d = os.path.join(CACHE, f"{clip['id']}_{key}"); os.makedirs(d, exist_ok=True)
    npz = os.path.join(d, 'flow.npz')
    if os.path.exists(npz):
        z = np.load(npz)
        return dict(dir=d, n=int(z['n']), cam=z['cam'], act=z['act'], grid=z['grid'])
    path, sw, sh, hdr = _src(clip)
    cw, ch, x, y = _crop(sw, sh)
    vf = f'fps={FFPS},crop={cw}:{ch}:{x}:{y},scale={W}:{H}:flags=area'
    if hdr: vf = f'fps={FFPS},crop={cw}:{ch}:{x}:{y},scale={W}:{H}:flags=area,' + sdr_chain(True)
    vf += ',format=rgb24'
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', path, '-vf', vf, '-an', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
    sz = W * H * 3
    cams, acts, grids = [], [], []
    prev, k = None, 0
    while True:
        buf = p.stdout.read(sz)
        if len(buf) < sz: break
        rgb = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        cv2.imwrite(os.path.join(d, f'{k:05d}.jpg'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        g = cv2.cvtColor(cv2.resize(rgb, (FW, FH), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        if prev is None:
            cams.append((0.0, 0.0)); acts.append(0.0); grids.append(np.zeros((GR, GC, 2), np.float16))
        else:
            fl = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            cm = np.median(fl.reshape(-1, 2), axis=0)
            res = fl - cm
            mag = np.hypot(res[..., 0], res[..., 1])
            s = FFPS / FW                                  # 像素/帧 → 画宽/秒
            cams.append((float(cm[0] * s), float(cm[1] * s)))
            acts.append(float(np.percentile(mag, 90) * s))
            gr = cv2.resize(res, (GC, GR), interpolation=cv2.INTER_AREA) * s
            grids.append(gr.astype(np.float16))
        prev = g; k += 1
    p.wait()
    out = dict(n=k, cam=np.array(cams, np.float32).reshape(-1, 2), act=np.array(acts, np.float32), grid=np.stack(grids) if grids else np.zeros((0, GR, GC, 2), np.float16))
    np.savez_compressed(npz, **out)
    out['dir'] = d
    return out


def _img(d, k): return os.path.join(d, f'{k:05d}.jpg')


def _sample_frames(n, fps, dur):
    """检测采样帧号（10fps 帧号），按 --fps 均匀取。"""
    ks, j = [], 0
    while True:
        k = int(round(j * FFPS / fps))
        if k >= n or j / fps > dur + 0.05: break
        ks.append(k); j += 1
    return ks


# ---------------- 第 4 步：轨迹 ----------------
def build_tracks(frames):
    """frames: [(t, [det...])]（按时间排序，混合 3fps 全词表帧和 10fps 补检帧）。相邻检测按 IoU / 中心距离串成轨迹。"""
    tracks, live = [], []
    for t, dets in frames:
        dets = [o for o in dets if o['label'] not in STATIC or o['conf'] >= 0.2]
        used = set()
        pairs = []
        for ti, tr in enumerate(live):
            lt, lb = tr['t'][-1], tr['box'][-1]
            dt = max(1e-3, t - lt)
            for i, o in enumerate(dets):
                if _group(o['label']) != tr['g']: continue
                iou = _iou(lb, o['box'])
                (cx0, cy0), (cx1, cy1) = _center(lb), _center(o['box'])
                dist = math.hypot(cx1 - cx0, cy1 - cy0)
                size = math.sqrt(max(_area(lb), _area(o['box'])))
                # 小物体被踢飞时一帧能挪很远：允许中心挪动 ≤ 0.12 + 1.2 画宽/秒 × 间隔；大东西按自身大小算
                lim = (0.05 + 0.8 * dt) if tr['g'] == 0 else max(0.6 * size, 0.08) + 0.5 * dt
                ratio = max(_area(lb), _area(o['box'])) / max(1e-5, min(_area(lb), _area(o['box'])))
                if iou >= 0.2 or (dist <= lim and ratio <= 4):
                    pairs.append((iou - dist, ti, i))
        taken_t = set()
        for _, ti, i in sorted(pairs, reverse=True):
            if ti in taken_t or i in used: continue
            tr = live[ti]
            if tr['t'][-1] == t: continue
            tr['t'].append(t); tr['box'].append(dets[i]['box']); tr['conf'].append(dets[i]['conf']); tr['labels'].append(dets[i]['label'])
            used.add(i); taken_t.add(ti)
        for i, o in enumerate(dets):
            if i in used or o['conf'] < (0.3 if o['label'] in LIVING else 0.15): continue
            tr = dict(g=_group(o['label']), t=[t], box=[o['box']], conf=[o['conf']], labels=[o['label']])
            tracks.append(tr); live.append(tr)
        live = [tr for tr in live if t - tr['t'][-1] <= 1.0]
    out = []
    for tr in tracks:
        if len(tr['t']) < 2 and tr['conf'][0] < 0.35: continue
        if tr['labels'][0] in LIVING and np.mean(tr['conf']) < 0.3 and len(tr['t']) < 6: continue      # 一闪而过的「鸟、牛」多是误检
        lab = max(set(tr['labels']), key=lambda l: sum(c for c, x in zip(tr['conf'], tr['labels']) if x == l))
        out.append(dict(label=lab, t=tr['t'], box=tr['box'], conf=tr['conf'], g=tr['g']))
    return out


def _box_at(tr, t):
    """轨迹在 t 时刻的框（线性插值；出了轨迹时间段返回 None）。"""
    ts = tr['t']
    if t < ts[0] - 1e-6 or t > ts[-1] + 1e-6: return None
    j = int(np.searchsorted(ts, t))
    if j >= len(ts): return tr['box'][-1]
    if j == 0 or ts[j] == t: return tr['box'][j]
    a, b = ts[j - 1], ts[j]; w = (t - a) / max(1e-6, b - a)
    return [tr['box'][j - 1][q] * (1 - w) + tr['box'][j][q] * w for q in range(4)]


def _cells(box, pad=0.0):
    x0, y0, x1, y1 = box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad
    c0, c1 = max(0, int(x0 * GC)), min(GC, int(math.ceil(x1 * GC)))
    r0, r1 = max(0, int(y0 * GR)), min(GR, int(math.ceil(y1 * GR)))
    if c1 <= c0: c1 = min(GC, c0 + 1)
    if r1 <= r0: r1 = min(GR, r0 + 1)
    return r0, r1, c0, c1


def local_motion(grid, k, box, pad=0.0):
    """第 k 帧（10fps）框里相对地面的运动：(中位位移向量, 平均运动强度)，画宽/秒。"""
    if k <= 0 or k >= len(grid): return np.zeros(2), 0.0
    r0, r1, c0, c1 = _cells(box, pad)
    g = grid[k, r0:r1, c0:c1].astype(np.float32).reshape(-1, 2)
    return np.median(g, axis=0), float(np.hypot(g[:, 0], g[:, 1]).mean())


# ---------------- 第 5 步：事件 ----------------
def _dedupe(evs, gap=0.5):
    out = []
    for e in sorted(evs, key=lambda e: -e.get('strength', 0)):
        if all(abs(e['t'] - x['t']) > gap or e['kind'] != x['kind'] for x in out): out.append(e)
    return sorted(out, key=lambda e: e['t'])


def track_events(tr, tracks, flow, dur):
    grid, cam = flow['grid'], flow['cam']
    n = len(grid)
    ts = tr['t']
    evs = []
    small = tr['label'] in SMALL
    living = tr['label'] in ACTORS
    actors = [o for o in tracks if o is not tr and o['label'] in ACTORS]
    t_a, t_b = ts[0], ts[-1]
    # 逐 10fps 帧：框（插值，轨迹结束后 0.6 秒内沿用最后的框——东西飞走后检测常跟丢）、框里的相对运动
    k0, k1 = max(1, int(round(t_a * FFPS))), min(n - 1, int(round((t_b + (0.6 if small else 0)) * FFPS)))
    ks = list(range(k0, k1 + 1))
    sp, mot, bxs = [], [], []
    for k in ks:
        b = _box_at(tr, k / FFPS) or tr['box'][-1]
        v, m = local_motion(grid, k, b, pad=0.02 if small else 0.0)
        sp.append(float(np.hypot(*v))); mot.append(m); bxs.append(b)
    sp, mot = np.array(sp), np.array(mot)

    def touching(t, b, pad=0.03):
        for o in actors:
            ob = _box_at(o, t)
            if ob is not None and _near(b, ob, pad): return o['label']
        return None

    # accelerate：小物体（或动物）相对地面的速度突然变大
    if small or living:
        thr = 0.35 if small else 0.6
        for i in range(3, len(ks)):
            pre = sp[max(0, i - 3):i].mean()
            if sp[i] >= thr and sp[i] >= 2.5 * max(pre, 0.05):
                L = i
                while L - 1 >= 0 and sp[L - 1] > 0.5 * sp[i] and L > i - 3: L -= 1      # 往前倒到「这一下」的起点
                t = ks[L] / FFPS
                if t > t_b + 0.3: continue
                w = touching(t, bxs[L], 0.05) if small else None
                evs.append(dict(t=round(t, 2), kind='accelerate', strength=round(float(sp[i]), 3), **({'with': w} if w else {})))
    # hit（打击者视角）：手 / 脚 / 人 / 动物朝一个物体冲过去，贴上的那一刻速度反向或急刹（捶、拍、踢、撞）
    if living:
        targets = [o for o in tracks if o is not tr and o['label'] not in ACTORS and o['label'] not in STATIC]
        for o in targets:
            us, gaps = [], []
            for k, b in zip(ks, bxs):
                ob = _box_at(o, k / FFPS)
                if ob is None: us.append(None); gaps.append(9); continue
                if _inside(b, ob) > 0.8: us.append(None); gaps.append(9); continue      # 车里的司机、屏幕里的人不算打
                v, _ = local_motion(grid, k, b)
                (ax, ay), (ox, oy) = _center(b), _center(ob)
                # 朝物体的方向：物体框上离打击者最近的点
                px, py = min(max(ax, ob[0]), ob[2]), min(max(ay, ob[1]), ob[3])
                dx, dy = px - ax, py - ay; ln = math.hypot(dx, dy)
                if ln < 1e-3: dx, dy, ln = ox - ax, oy - ay, max(1e-3, math.hypot(ox - ax, oy - ay))
                us.append(float(v[0] * dx / ln + v[1] * dy / ln))
                gaps.append(max(0.0, max(ob[0] - b[2], b[0] - ob[2], ob[1] - b[3], b[1] - ob[3])))
            for i in range(2, len(ks) - 1):
                if None in (us[i - 2], us[i - 1], us[i]) or gaps[i] > 0.03: continue
                pre = max(us[i - 2], us[i - 1])
                if pre >= 0.08 and us[i] <= 0.3 * pre and pre - us[i] >= 0.12:
                    evs.append(dict(t=round(ks[i] / FFPS, 2), kind='hit', strength=round(pre - us[i], 3), **{'on': o['label']}))
    # hit（被打物体视角）：有人 / 手 / 动物贴着，物体那一块的运动冲上去又急刹
    if not living:
        for i in range(2, len(ks) - 2):
            if mot[i] < 0.25 or mot[i] < mot[i - 1] or mot[i] < mot[i + 1]: continue
            base = np.median(mot[max(0, i - 10):i + 10])
            if mot[i] < 2.5 * max(base, 0.05): continue
            after = mot[i + 1:i + 3].min()
            if after > 0.45 * mot[i]: continue
            w = touching(ks[i] / FFPS, bxs[i], 0.02)
            if not w: continue
            evs.append(dict(t=round(ks[i] / FFPS, 2), kind='hit', strength=round(float(mot[i]), 3), **{'with': w}))
    # stop：人 / 动物从快速移动突然停下（creatures 急停：前 0.5 秒平均位移大、后 0.4 秒掉到 1/3 以下）
    if living:
        size = np.array([math.sqrt(max(_area(b), 1e-4)) for b in bxs])
        rel = sp / np.maximum(size, 0.05)
        ok = np.mean(tr['conf']) >= 0.4 and np.median([_area(b) for b in tr['box']]) >= 0.01
        for i in range(5, len(ks) - 3) if ok else []:
            a, b = rel[i - 5:i].mean(), rel[i:i + 4].mean()
            if 1.0 < a < 6.0 and b < 0.35 * a and cam[ks[i - 5]:ks[i + 3]].std(axis=0).max() < 1.5:     # 甩镜头时不算
                evs.append(dict(t=round(ks[i] / FFPS, 2), kind='stop', strength=round(float(a), 3)))
    # contact：小物体和人 / 动物从分开变成挨着（检测帧上判断，连续 2 帧以上挨着才算）
    if small:
        tc = [touching(t, b) for t, b in zip(ts, tr['box'])]
        for j in range(1, len(ts) - 1):
            if tc[j] and tc[j + 1] and not tc[j - 1]:
                evs.append(dict(t=round(ts[j], 2), kind='contact', strength=0.5, **{'with': tc[j]}))
    # enter / exit：从画面边上进来、从画面边上出去
    # 同组别的轨迹在附近断开又接上（检测断档）不算进出画
    def at_edge(b, m=0.04): return b[0] < m or b[1] < m or b[2] > 1 - m or b[3] > 1 - m
    sib = [o for o in tracks if o is not tr and o['g'] == tr['g']]
    solid = len(ts) >= 3 and np.mean(tr['conf']) >= (0.15 if small else 0.3)
    if solid and t_a > 0.5 and at_edge(tr['box'][0]) and not any(0 <= t_a - o['t'][-1] <= 0.8 for o in sib):
        evs.append(dict(t=round(t_a, 2), kind='enter', strength=0.3))
    if solid and t_b < dur - 0.5 and at_edge(tr['box'][-1], 0.08 if small else 0.04) and not any(0 <= o['t'][0] - t_b <= 0.8 for o in sib):
        w = None
        if small:                                   # 小物体被弄出画：最后 0.5 秒里挨着谁
            w = next((x for x in (touching(t, b, 0.05) for t, b in zip(ts, tr['box']) if t >= t_b - 0.5) if x), None)
        evs.append(dict(t=round(t_b, 2), kind='exit', strength=0.6 if w else 0.3, **({'with': w} if w else {})))
    evs = _dedupe(evs)
    # 每条轨迹的逐检测帧速度（框中心位移扣掉镜头运动，画宽/秒）
    speed = []
    for j in range(len(ts)):
        if j == 0: speed.append(0.0); continue
        dt = max(1e-3, ts[j] - ts[j - 1])
        (ax, ay), (bx, by) = _center(tr['box'][j - 1]), _center(tr['box'][j])
        ka, kb = int(round(ts[j - 1] * FFPS)), int(round(ts[j] * FFPS))
        cm = cam[ka + 1:kb + 1].sum(axis=0) / FFPS if kb > ka else np.zeros(2)       # 这段时间里镜头带着画面挪了多少
        speed.append(round(float(math.hypot(bx - ax - cm[0], by - ay - cm[1]) / dt), 3))
    return evs, speed


# ---------------- 第 6 步：主体状态段 ----------------
def subject_state(tracks, flow, dur):
    living = [tr for tr in tracks if tr['label'] in LIVING and len(tr['t']) >= 3]
    if not living: return [], None
    main = max(living, key=lambda tr: sum(_area(b) ** 0.5 * c for b, c in zip(tr['box'], tr['conf'])))
    grid = flow['grid']
    props = [tr for tr in tracks if tr['label'] in SMALL]
    rows = []
    for t in np.arange(main['t'][0], main['t'][-1] + 1e-6, 0.5):
        vals = []
        for k in range(int(round(t * FFPS)), int(round(min(t + 0.5, main['t'][-1]) * FFPS)) + 1):
            b = _box_at(main, k / FFPS)
            if b is None: continue
            v, m = local_motion(grid, k, b)
            vals.append((float(np.hypot(*v)) / max(math.sqrt(_area(b)), 0.05), m))
        if not vals: continue
        rel = float(np.median([v[0] for v in vals])); act = float(np.median([v[1] for v in vals]))
        b = _box_at(main, t) or main['box'][0]
        play = any((pb := _box_at(p, t)) is not None and _near(b, pb, 0.02) for p in props)
        kind = 'run' if rel >= 1.0 else 'walk' if rel >= 0.25 else ('play' if play and act >= 0.15 else 'still')
        if play and kind == 'walk': kind = 'play'
        rows.append((round(float(t), 2), kind))
    segs = []
    for t, kind in rows:
        if segs and segs[-1]['kind'] == kind and t - segs[-1]['t1'] <= 0.6: segs[-1]['t1'] = round(min(dur, t + 0.5), 2)
        else: segs.append(dict(t0=t, t1=round(min(dur, t + 0.5), 2), kind=kind, who=main['label']))
    return segs, main


# ---------------- 主流程 ----------------
def _detect(images, vocab, conf, tmp):
    """一次调用识别环境跑完所有图片（模型只加载一次）。"""
    out = os.path.join(tmp, f'det_{hashlib.md5(json.dumps([images[:3], len(images), vocab, conf]).encode()).hexdigest()[:10]}.json')
    if not os.path.exists(out):
        perceive.run_jobs([dict(op='detect', images=images, out=out, vocab=vocab, conf=conf)], tmp)
    return json.load(open(out))


def _relabel_map(note):
    """按 footage_notes 的受控字段纠正常见误认：人工标了狗 / 猫、没标牛羊马时，「牛、羊、马」都是这只狗 / 猫（柯基常被认成牛）。"""
    objs = set((note or {}).get('objects') or [])
    pet = 'dog' if 'dog' in objs else 'cat' if 'cat' in objs else ('dog' if 'pet' == (note or {}).get('kind') and 'cat' not in objs else None)
    return {l: pet for l in ('cow', 'sheep', 'horse') if pet and l not in objs}


def _clean(dets, keep=0.1, cap=25, remap=None):
    out = []
    for o in dets:
        if o['conf'] < keep: continue
        out.append(dict(label=(remap or {}).get(o['label'], o['label']), conf=round(o['conf'], 3), box=[round(v, 3) for v in o['box']]))
    return out[:cap]


def build(work, fps=3, only=None, jobs=6, force=False, quiet=False):
    """补建缺的索引，返回 {素材id: 索引}。识别环境不可用时返回 {}（编排器退回老逻辑）。"""
    if not perceive.available(): return {}
    foot = load_json(os.path.join(work, 'footage.json'))
    clips = [c for c in foot['clips'] if not only or c['id'] in only]
    idir = os.path.join(work, 'index'); os.makedirs(idir, exist_ok=True)
    todo = []
    for c in clips:
        key = clip_key(c, fps)
        p = os.path.join(idir, f"{c['id']}.json")
        if not force and os.path.exists(p):
            try:
                if load_json(p).get('key') == key: continue
            except Exception: pass
        todo.append((c, key))
    if not todo: return load_index(work)
    T = time.time()
    log = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    log(f'素材索引：{len(todo)} 段要建（{fps}fps 检测 + 10fps 光流）')
    # 1-2 解码 + 光流：多进程
    flows = {}
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = {c['id']: ex.submit(stage_decode, c, fps, key) for c, key in todo}
        for cid, f in futs.items(): flows[cid] = f.result()
    log(f'  解码 + 光流 {time.time() - T:.0f}s')
    notes = {}
    np_ = os.path.join(work, 'footage_notes.json')
    if os.path.exists(np_):
        try: notes = load_json(np_)
        except Exception: notes = {}
    # 3a 全词表检测
    tmp = os.path.join(CACHE, '_det'); os.makedirs(tmp, exist_ok=True)
    samples = {c['id']: _sample_frames(flows[c['id']]['n'], fps, c['duration']) for c, _ in todo}
    imgs = [_img(flows[cid]['dir'], k) for cid, ks in samples.items() for k in ks]
    det = _detect(imgs, VOCAB, 0.1, tmp) if imgs else {}
    log(f'  全词表检测 {len(imgs)} 张 {time.time() - T:.0f}s')
    # 3b 小物体时间段 10fps 补检
    # 哪些时间段要补检：这一刻小物体挨着人 / 动物（前后 1.5 秒）；
    # 素材整体像「有东西可玩」（人工备注里有小物体或是宠物素材，或者哪一刻认出过像样的小物体）时，人 / 动物在画面里的时段全补检
    # （小物体被叼着、压在鼻子底下时 3fps 常常一次都认不出来）
    fine = {}
    for c, _ in todo:
        cid, fl = c['id'], flows[c['id']]
        note = notes.get(cid) or {}
        dsall = [det.get(_img(fl['dir'], k), []) for k in samples[cid]]
        playful = bool(SMALL & set(note.get('objects') or [])) or note.get('kind') == 'pet' or \
            any(o['label'] in SMALL and o['conf'] >= 0.25 and _area(o['box']) < 0.12 for ds in dsall for o in ds)
        spans = []
        for k, ds in zip(samples[cid], dsall):
            sm = [o for o in ds if o['label'] in SMALL and o['conf'] >= 0.12 and _area(o['box']) < 0.12]
            lv = [o for o in ds if o['label'] in ACTORS and o['conf'] >= 0.25]
            if any(_near(s['box'], a['box'], 0.08) for s in sm for a in lv):
                spans.append((k - 15, k + 15))
            elif playful and any(a['label'] in LIVING and a['conf'] >= 0.3 for a in lv):
                spans.append((k - 5, k + 5))
        ks = sorted({k for a, b in spans for k in range(max(0, a), min(fl['n'], b + 1))} - set(samples[cid]))
        fine[cid] = ks
    fimgs = [_img(flows[cid]['dir'], k) for cid, ks in fine.items() for k in ks]
    fdet = _detect(fimgs, FINE_VOCAB, 0.08, tmp) if fimgs else {}
    log(f'  小物体补检 {len(fimgs)} 张 {time.time() - T:.0f}s')
    # 4-6 轨迹、事件、状态
    for c, key in todo:
        cid, fl = c['id'], flows[c['id']]
        dur = round(c['duration'], 3)
        ts = [round(k / FFPS, 2) for k in samples[cid]]
        remap = _relabel_map(notes.get(cid))
        dets = [_clean(det.get(_img(fl['dir'], k), []), remap=remap) for k in samples[cid]]
        allf = [(t, d) for t, d in zip(ts, dets)] + [(round(k / FFPS, 2), _clean(fdet.get(_img(fl['dir'], k), []), keep=0.08, remap=remap)) for k in fine[cid]]
        allf.sort(key=lambda x: x[0])
        tracks = build_tracks(allf)
        out_tr = []
        for i, tr in enumerate(tracks):
            evs, speed = track_events(tr, tracks, fl, dur)
            out_tr.append(dict(id=i, label=tr['label'], t=tr['t'], box=[[round(v, 3) for v in b] for b in tr['box']],
                               conf=[round(v, 3) for v in tr['conf']], speed=speed, events=evs))
        state, main = subject_state(tracks, fl, dur)
        # 逐采样时刻的镜头运动 / 局部运动：取采样时刻前后各 1/(2fps) 秒里的平均
        cam, act = [], []
        half = max(1, int(round(FFPS / fps / 2)))
        for k in samples[cid]:
            a, b = max(1, k - half), min(fl['n'], k + half + 1)
            cv = fl['cam'][a:b]; av = fl['act'][a:b]
            cam.append(round(float(np.hypot(cv[:, 0], cv[:, 1]).mean()) if len(cv) else 0.0, 3))
            act.append(round(float(av.mean()) if len(av) else 0.0, 3))
        idx = dict(clip=cid, key=key, version=VERSION, dur=dur, fps=fps, crop=list(CROP), zoom=ZOOM, t=ts, cam=cam, act=act,
                   dets=dets, tracks=out_tr, state=state, subject=(tracks.index(main) if main else None),
                   flow=dict(fps=FFPS, t=[round(k / FFPS, 2) for k in range(fl['n'])],
                             cam=[round(float(math.hypot(*v)), 3) for v in fl['cam']], act=[round(float(v), 3) for v in fl['act']]))
        save_json(idx, os.path.join(idir, f'{cid}.json'))
    log(f'素材索引完成：{len(todo)} 段，{time.time() - T:.0f}s → {idir}')
    return load_index(work)


def load_index(work, ids=None):
    """读全部索引 → {素材id: 索引}。字段：
    clip, dur, fps, t（检测采样时刻）, cam / act（每个采样时刻的镜头运动 / 画面内局部运动，画宽/秒）,
    dets（每个采样时刻的检测，框是默认裁切 3:4 画面的 0-1 坐标）,
    tracks（id, label, t, box, conf, speed 画宽/秒, events[{t, kind, strength, with?}]；kind ∈ accelerate|hit|stop|contact|enter|exit）,
    state（主体状态段 [{t0, t1, kind: still|walk|run|play, who}]）, subject（主体轨迹 id）,
    flow（10fps 的 t / cam / act，找稳的入点、对拍点用）。"""
    d = os.path.join(work, 'index')
    out = {}
    if not os.path.isdir(d): return out
    for f in sorted(os.listdir(d)):
        if not f.endswith('.json'): continue
        cid = f[:-5]
        if ids and cid not in ids: continue
        try: out[cid] = load_json(os.path.join(d, f))
        except Exception: pass
    return out


# ---------------- 给编排器用的小查询 ----------------
def presence(idx, labels, t0, t1, min_area=0.0, max_area=1.0, whole=False):
    """[t0, t1] 里每个采样时刻有没有 labels 里的东西（面积在范围内；whole=True 要求框不碰画边）。返回 (出现比例, 最大面积, 最可信的框)。"""
    labels = set(labels); hit = tot = 0; best = (0.0, None); amax = 0.0
    for t, ds in zip(idx['t'], idx['dets']):
        if t < t0 - 1e-6 or t > t1 + 1e-6: continue
        tot += 1
        ok = [o for o in ds if o['label'] in labels and min_area <= _area(o['box']) <= max_area and
              (not whole or (o['box'][0] > 0.01 and o['box'][1] > 0.01 and o['box'][2] < 0.99 and o['box'][3] < 0.99))]
        if ok:
            hit += 1; o = max(ok, key=lambda o: o['conf'])
            amax = max(amax, _area(o['box']))
            if o['conf'] > best[0]: best = (o['conf'], o['box'])
    return (hit / tot if tot else 0.0), amax, best[1]


def events(idx, kinds=None, labels=None):
    """全部事件拍平：[{t, kind, label, track, strength, with?}]，按时间排序。"""
    out = []
    for tr in idx.get('tracks', []):
        if labels and tr['label'] not in labels: continue
        for e in tr['events']:
            if kinds and e['kind'] not in kinds: continue
            out.append(dict(e, label=tr['label'], track=tr['id']))
    return sorted(out, key=lambda e: e['t'])


def focus_box(idx, t0, t1, prefer=None, zoom=1.0):
    """[t0, t1] 里画面主体的框（默认裁切 3:4 画面的 0-1 坐标；zoom > 1 的跳切推近位换算到放大后的画面），给渲染的运镜当放大中心和幅度上限。
    挑轨迹：prefer 里的标签（这个镜头位包装要贴的东西）> 索引认定的主体 > 人 / 动物 > 其他物体，同一档比「出现时长 × 面积」；
    要在这段时间里出现 40% 以上。框取这段时间里各边 10%-90% 分位的外包，去掉偶尔跳一下的检测框。找不到返回 None。"""
    span = max(t1 - t0, 1e-3)
    best = None
    for tr in idx.get('tracks', []):
        pts = [b for t, b in zip(tr['t'], tr['box']) if t0 - 0.05 <= t <= t1 + 0.05]
        ts = [t for t in tr['t'] if t0 - 0.05 <= t <= t1 + 0.05]
        if len(pts) < 2: continue
        cov = min(1.0, (ts[-1] - ts[0] + 0.33) / span)
        area = float(np.mean([_area(b) for b in pts]))
        if cov < 0.4 or area < 0.004: continue
        tier = 3 if prefer and tr['label'] in prefer else 2 if tr['id'] == idx.get('subject') else 1 if tr['label'] in LIVING else 0
        sc = (tier, cov * math.sqrt(area))
        if best is None or sc > best[0]: best = (sc, np.array(pts, np.float64))
    if best is None: return None
    b = best[1]
    box = [np.percentile(b[:, 0], 10), np.percentile(b[:, 1], 10), np.percentile(b[:, 2], 90), np.percentile(b[:, 3], 90)]
    if zoom > 1: box = [(v - 0.5) * zoom + 0.5 for v in box]
    return [round(float(v), 4) for v in box]


def steadiness(idx, t0, t1):
    """[t0, t1] 里镜头运动的平均值（画宽/秒，越小越稳）。"""
    fl = idx.get('flow') or {}
    v = [c for t, c in zip(fl.get('t', []), fl.get('cam', [])) if t0 <= t <= t1]
    return float(np.mean(v)) if v else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work')
    ap.add_argument('--fps', type=float, default=3)
    ap.add_argument('--only', default='')
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    if not perceive.available():
        print('没装识别环境（setup_vision.sh），不建索引'); return
    only = set(x.strip() for x in a.only.split(',') if x.strip()) or None
    fps = int(a.fps) if float(a.fps).is_integer() else a.fps
    idx = build(a.work, fps=fps, only=only, jobs=a.jobs, force=a.force)
    for cid, ix in sorted(idx.items()):
        if only and cid not in only: continue
        ev = events(ix)
        labs = {}
        for tr in ix['tracks']: labs[tr['label']] = labs.get(tr['label'], 0) + len(tr['t'])
        top = sorted(labs.items(), key=lambda x: -x[1])[:6]
        print(f"{cid} {ix['dur']:.1f}s 物体：{', '.join(l for l, _ in top)}；事件 {len(ev)}："
              + '，'.join(f"{e['t']:.1f}s {e['label']} {e['kind']}" + (f"←{e['with']}" if e.get('with') else '') for e in ev[:8])
              + (f"；主体 {ix['state'][0]['who']} " + ' '.join(f"{s['t0']:.0f}-{s['t1']:.0f}{s['kind']}" for s in ix['state'][:6]) if ix['state'] else ''))


if __name__ == '__main__':
    main()

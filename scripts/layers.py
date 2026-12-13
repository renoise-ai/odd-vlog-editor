"""图层能力：逐帧蒙版（抠轮廓并跟住）、前景遮挡、平面跟踪、9:16 卡片画幅。render.py 和转场、包装共用。

蒙版怎么来：计划里每个镜头位可以写
  "masks": {"subject": {"box": [x0, y0, x1, y1]}            主体（转场、主体特效用）
            "fg": {"boxes": [[...], [...]]} 或 {"labels": ["tree trunk", "person"]}}   前景遮挡物（字和贴纸躲在它后面）
坐标是这个镜头位第一帧（裁好 3:4、未加运镜）的 0-1 归一化框；写 labels 时自动用开放词表检测找框。
渲染前统一调用识别环境逐帧跟踪，结果缓存在 <工作目录>/cache/masks/，换了入点、裁切、框才会重算。
"""
import hashlib, json, os, subprocess
import cv2
import numpy as np
from PIL import Image, ImageDraw
from common import FPS
import perceive

MW, MH = 540, 720          # 蒙版计算分辨率（渲染时再放大）


MASK_VERSION = 2           # 抠图算法改了就加 1，旧缓存自动作废（2：多物体跟踪按重合度认回各自的物体）


def _key(*parts):
    return hashlib.md5(json.dumps([MASK_VERSION, *parts], sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def needed_masks(ps, transitions_in, transitions_out, needs):
    """这个镜头位需要哪些蒙版：计划里写了的 + 转场和包装声明要用的（needs 由调用方汇总）。"""
    want = dict(ps.get('masks') or {})
    for name in needs:
        want.setdefault(name, {'labels': ['person', 'dog', 'cat', 'cup', 'bottle', 'car']} if name == 'subject' else {})
    return {k: v for k, v in want.items() if v}


def prepare(work, slots, decode_fn):
    """slots: [(slot_i, clip, t_in, n, crop, zoom, spec)]；decode_fn(clip, t_in, n, crop, zoom, w, h) 返回未加运镜的帧。
    返回 {slot_i: {name: uint8 数组 [帧, MH, MW]}}。没装识别环境时返回空字典（调用方自动退回不需要蒙版的手法）。"""
    if not perceive.available() or not slots: return {}
    cdir = os.path.join(work, 'cache', 'masks'); os.makedirs(cdir, exist_ok=True)
    out, jobs, todo = {}, [], []
    det_jobs = []
    for si, clip, t_in, n, crop, zoom, spec in slots:
        for name, sp in spec.items():
            if 'labels' in sp and 'box' not in sp and 'boxes' not in sp:
                img = os.path.join(cdir, f'slot{si:02d}_{_key(clip["id"], t_in, crop, zoom)}.jpg')
                if not os.path.exists(img):
                    f = decode_fn(clip, t_in, 1, crop, zoom, MW, MH)[0]
                    cv2.imwrite(img, cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
                det_jobs.append((si, name, sp, img))
    if det_jobs:
        dj = os.path.join(cdir, '_det.json')
        perceive.run_jobs([dict(op='detect', images=sorted({d[3] for d in det_jobs}), out=dj)], cdir)
        det = json.load(open(dj))
        need_depth = []
        for si, name, sp, img in det_jobs:
            if name == 'subject':
                sp['boxes'] = pick_subject(det[img], sp['labels'])
                if not sp['boxes']: need_depth.append((sp, img))
            else:
                sp['boxes'] = [o['box'] for o in det[img] if o['label'] in sp['labels']][:4]
        if need_depth:
            # 认不出是什么东西（巨型雕塑、墙面装置……）：取画面中间区域里离镜头最近的那一点，让抠轮廓模型按这个点抠
            outs = [img[:-4] + '_depth.png' for _, img in need_depth]
            perceive.run_jobs([dict(op='depth', images=[i for _, i in need_depth], outs=outs)], cdir)
            for (sp, img), dp in zip(need_depth, outs):
                d = cv2.GaussianBlur(cv2.imread(dp, cv2.IMREAD_GRAYSCALE).astype(np.float32), (0, 0), 15)
                hh, ww = d.shape
                y0, y1, x0, x1 = int(hh * 0.2), int(hh * 0.8), int(ww * 0.2), int(ww * 0.8)
                yy, xx = np.unravel_index(np.argmax(d[y0:y1, x0:x1]), (y1 - y0, x1 - x0))
                sp['points'] = [[round((xx + x0) / ww, 4), round((yy + y0) / hh, 4)]]
    for si, clip, t_in, n, crop, zoom, spec in slots:
        for name, sp in spec.items():
            boxes = [sp['box']] if sp.get('box') else sp.get('boxes') or []
            points = sp.get('points') or []
            if not boxes and not points: continue
            k = _key(clip['id'], t_in, n, crop, zoom, boxes, points)
            npz = os.path.join(cdir, f'slot{si:02d}_{name}_{k}.npz')
            if not os.path.exists(npz):
                vid = os.path.join(cdir, f'slot{si:02d}_{k}.mp4')
                frames = decode_fn(clip, t_in, n, crop, zoom, MW, MH)
                enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{MW}x{MH}', '-r', str(FPS),
                                        '-i', '-', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', vid], stdin=subprocess.PIPE)
                for f in frames: enc.stdin.write(np.ascontiguousarray(f).tobytes())
                enc.stdin.close(); enc.wait()
                jobs.append(dict(op='track', video=vid, boxes=boxes, points=points, out=npz))
            todo.append((si, name, npz, n))
    if jobs:
        print(f'逐帧抠轮廓：{len(jobs)} 段', flush=True)
        perceive.run_jobs(jobs, cdir)
    for si, name, npz, n in todo:
        m = np.load(npz)['masks']
        u = m.max(axis=0)                       # 多个物体合成一张
        if name == 'subject': u = np.stack([clean_mask(x) for x in u])
        if len(u) < n: u = np.concatenate([u, np.repeat(u[-1:], n - len(u), 0)])
        out.setdefault(si, {})[name] = u[:n]
    return out


def detect_slots(work, items, decode_fn):
    """items: [(slot_i, clip, t_in, crop, zoom)]，在每个镜头位第一帧里跑开放词表检测，返回 {slot_i: [物体]}（框是原始画面归一化坐标）。"""
    if not perceive.available() or not items: return {}
    cdir = os.path.join(work, 'cache', 'masks'); os.makedirs(cdir, exist_ok=True)
    imgs = {}
    for si, clip, t_in, crop, zoom in items:
        img = os.path.join(cdir, f'slot{si:02d}_{_key(clip["id"], t_in, crop, zoom)}.jpg')
        if not os.path.exists(img):
            f = decode_fn(clip, t_in, 1, crop, zoom, MW, MH)[0]
            cv2.imwrite(img, cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        imgs[si] = img
    dj = os.path.join(cdir, '_det_open.json')
    perceive.run_jobs([dict(op='detect', images=sorted(set(imgs.values())), out=dj)], cdir)
    det = json.load(open(dj))
    return {si: det[img] for si, img in imgs.items()}


# 主体挑选：同义的类别互通（躺着的长毛猫常被认成狗），人手里拿着的东西一起算进主体
SYN = {'cat': ['cat', 'dog'], 'dog': ['dog', 'cat'], 'cup': ['cup', 'mug', 'drink cup', 'coffee cup', 'milk tea cup'],
       'toy': ['toy', 'plush toy', 'statue'], 'statue': ['statue', 'toy', 'plush toy'], 'car': ['car', 'bus', 'truck', 'tram', 'train'],
       'train': ['train', 'tram', 'bus']}
LIVING = ['person', 'dog', 'cat', 'cow', 'sheep', 'horse', 'bird', 'duck']
HELD = {'cup', 'mug', 'coffee cup', 'milk tea cup', 'drink cup', 'bottle', 'can', 'phone', 'bag', 'shopping bag', 'hat', 'umbrella',
        'ball', 'balloon', 'book', 'magazine', 'ice cream', 'food', 'flower', 'toy', 'plush toy', 'cake', 'bread', 'fruit'}
BACKGROUND = {'building', 'window', 'door', 'tree', 'bridge', 'tower', 'bench', 'chair', 'round table', 'street lamp', 'lamp',
              'traffic light', 'pillar', 'tree trunk', 'plant', 'leaf', 'sun', 'moon', 'street sign', 'shop sign', 'billboard',
              'screen', 'neon sign', 'poster', 'stop sign'}


def _area(b): return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def pick_subject(objs, labels):
    """从检测结果里挑主体框：先按指定类别（含同义类别），再退到人和动物，再退到画面里最可信的非背景物体。
    主体是人时，把和人重叠的手持物（杯子、手机、包……）一起算进去，免得抠出来的人手里少一块。没有合适的返回空列表。"""
    want = []
    for l in labels: want += [x for x in SYN.get(l, [l]) if x not in want]
    tiers = [[o for o in objs if o['label'] in want],
             [o for o in objs if o['label'] in LIVING],
             [o for o in objs if o['label'] not in BACKGROUND and 0.02 < _area(o['box']) < 0.7 and o['conf'] >= 0.25]]
    main = None
    for tier in tiers:
        tier = [o for o in tier if _area(o['box']) > 0.004]
        if tier:
            main = max(tier, key=lambda o: (o['conf'] ** 0.5) * _area(o['box']) ** 0.5); break
    if main is None: return []
    boxes = [main['box']]
    if main['label'] == 'person':
        # 并肩的几个人一起算主体（情侣、朋友）：和主体框横向间距 < 0.1 画宽、高度相近的人一起抠，不只带走其中一个
        mx0, my0, mx1, my1 = main['box']
        for o in objs:
            b = o['box']
            if o is main or o['label'] != 'person' or o['conf'] < 0.3: continue
            gap = max(b[0] - mx1, mx0 - b[2], 0.0)
            if gap < 0.1 and 0.6 < (b[3] - b[1]) / max(1e-3, my1 - my0) < 1.6: boxes.append(b)
        x0, y0, x1, y1 = main['box']; ex = 0.1 * (x1 - x0)
        for o in objs:
            if o['label'] in HELD and o is not main:
                b = o['box']
                inter = _area([max(b[0], x0 - ex), max(b[1], y0 - ex), min(b[2], x1 + ex), min(b[3], y1 + ex)])
                if inter > 0.5 * _area(b): boxes.append(b)
    return boxes


def clean_mask(m):
    """主体蒙版去杂：去掉零碎小块（抠人时带进来的影子、地面碎片），只留和最大块相当的连通区域，填掉内部小洞。"""
    b = (m > 127).astype(np.uint8)
    if not b.any(): return m
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
    if n <= 1: return b * 255
    big = st[1:, cv2.CC_STAT_AREA].max()
    keep = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.25 * big])
    inv = (~keep).astype(np.uint8)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(inv, 4)
    for i in range(1, n2):
        x, y, w_, h_, a_ = st2[i]
        if a_ < 0.02 * keep.size and x > 0 and y > 0 and x + w_ < keep.shape[1] and y + h_ < keep.shape[0]:
            keep[lab2 == i] = True
    return keep.astype(np.uint8) * 255


def mask_at(masks, name, k, mat, w, h, feather=0):
    """第 k 帧的蒙版，放大到渲染分辨率并套上同一帧的运镜，返回 0-1 浮点。"""
    if not masks or name not in masks: return None
    arr = masks[name]
    m = cv2.resize(arr[min(k, len(arr) - 1)], (w, h), interpolation=cv2.INTER_LINEAR)
    if mat is not None:
        m = cv2.warpAffine(m, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if feather: m = cv2.GaussianBlur(m, (0, 0), feather)
    return m.astype(np.float32) / 255


def occlude(base_rgb, behind_rgba, fg):
    """字和贴纸夹在背景和前景之间：先把 behind 层盖到画面上，再把前景物体的原像素按蒙版放回最上面。"""
    a = behind_rgba[..., 3:4].astype(np.float32) / 255
    if fg is not None: a = a * (1 - fg[..., None])
    out = base_rgb.astype(np.float32) * (1 - a) + behind_rgba[..., :3].astype(np.float32) * a
    return out.astype(np.uint8)


# ---------- 平面跟踪 ----------

def plane_track(frames, quad, k0=0):
    """quad：第 k0 帧上一块平面（地面、墙、屏幕、挡风玻璃）的四个角像素坐标。
    在这块区域里选特征点一路跟踪，每帧求单应性矩阵（第 k0 帧 → 第 k 帧），返回每帧四个角的位置。
    和运镜测量一样用「锚点帧直接对当前帧」，避免误差累积；k0 之前的帧沿用 k0 的位置。"""
    q0 = np.array(quad, np.float32)
    n = len(frames)
    quads = [q0.copy() for _ in range(n)]
    g0 = cv2.cvtColor(frames[k0], cv2.COLOR_RGB2GRAY)
    m = np.zeros_like(g0)
    hull = cv2.convexHull(q0.astype(np.int32))
    cv2.fillConvexPoly(m, hull, 255)
    m = cv2.dilate(m, np.ones((25, 25), np.uint8))
    p0 = cv2.goodFeaturesToTrack(g0, 300, 0.01, 5, mask=m)
    if p0 is None or len(p0) < 8: return quads
    anchor_q, anchor_p = q0.copy(), p0.reshape(-1, 2)
    p, prev = anchor_p.copy(), g0
    Hc = np.eye(3)
    for k in range(k0 + 1, n):
        g = cv2.cvtColor(frames[k], cv2.COLOR_RGB2GRAY)
        if p is None or len(p) < 4:                     # 跟丢了：停在上一帧的位置，换这一帧重新找特征点
            quads[k] = quads[k - 1].copy(); anchor_q = quads[k].copy(); Hc = np.eye(3)
            mm = np.zeros_like(g); cv2.fillConvexPoly(mm, cv2.convexHull(anchor_q.astype(np.int32)), 255)
            np_ = cv2.goodFeaturesToTrack(g, 300, 0.01, 5, mask=cv2.dilate(mm, np.ones((25, 25), np.uint8)))
            anchor_p = p = (np_.reshape(-1, 2) if np_ is not None else None); prev = g
            continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p.astype(np.float32), None, winSize=(21, 21), maxLevel=4)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(g, prev, p1, None, winSize=(21, 21), maxLevel=4)
        good = (st.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (np.linalg.norm(pb.reshape(-1, 2) - p.reshape(-1, 2), axis=1) < 1.0)
        anchor_p, p = anchor_p[good], p1.reshape(-1, 2)[good]
        if len(p) >= 8:
            Hm, inl = cv2.findHomography(anchor_p, p, cv2.RANSAC, 3.0)
            if Hm is not None and inl.mean() > 0.5: Hc = Hm
        q = cv2.perspectiveTransform(anchor_q.reshape(-1, 1, 2), Hc).reshape(-1, 2)
        quads[k] = q
        if len(p) < 40:                         # 跟丢太多，换锚点
            anchor_q = q.copy(); Hc = np.eye(3)
            mm = np.zeros_like(g); cv2.fillConvexPoly(mm, cv2.convexHull(q.astype(np.int32)), 255)
            np_ = cv2.goodFeaturesToTrack(g, 300, 0.01, 5, mask=cv2.dilate(mm, np.ones((25, 25), np.uint8)))
            if np_ is not None and len(np_) >= 8: anchor_p = np_.reshape(-1, 2); p = anchor_p.copy()
        prev = g
    return quads


def warp_to_quad(img, quad, w, h):
    """把一张 RGBA 贴图按透视贴到画面上四个角的位置，返回整幅 RGBA 图层。"""
    src = np.array([[0, 0], [img.width, 0], [img.width, img.height], [0, img.height]], np.float32)
    Hm = cv2.getPerspectiveTransform(src, np.array(quad, np.float32))
    arr = cv2.warpPerspective(np.array(img), Hm, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return Image.fromarray(arr, 'RGBA')


# ---------- 画幅 ----------

def canvas_spec(tpl, plan):
    """画幅：模板默认值，计划里 "canvas": "3:4" 或 "9:16_card" 可改。卡片坐标按 1080x1920 给。"""
    c = plan.get('canvas') or tpl.get('canvas')
    if c == '3:4' or isinstance(c, list) or not c: return None
    if c == '9:16_card': return dict(frame='9:16_card', card=[54, 312, 972, 1296], radius=0)
    if isinstance(c, dict) and c.get('frame') == '9:16_card':
        return dict(frame='9:16_card', card=c.get('card', [54, 312, 972, 1296]), radius=c.get('radius', 0))
    return None


class Canvas:
    """把 3:4 的成品画面放进 9:16 黑底卡片里。sc 是预览缩放。"""
    def __init__(self, spec, sc):
        self.spec = spec; self.sc = sc
        if spec is None:
            self.size = None; return
        x, y, cw, ch = [int(round(v * sc)) for v in spec['card']]
        self.size = (int(1080 * sc) // 2 * 2, int(1920 * sc) // 2 * 2)
        self.box = (x, y, cw, ch)
        m = Image.new('L', (cw, ch), 0)
        ImageDraw.Draw(m).rounded_rectangle([0, 0, cw - 1, ch - 1], radius=int(spec.get('radius', 0) * sc), fill=255)
        self.alpha = np.array(m, np.float32)[..., None] / 255

    def video(self, rgb):
        if self.size is None: return rgb
        x, y, cw, ch = self.box
        out = np.zeros((self.size[1], self.size[0], 3), np.uint8)
        card = cv2.resize(rgb, (cw, ch), interpolation=cv2.INTER_AREA)
        out[y:y + ch, x:x + cw] = (card * self.alpha).astype(np.uint8)
        return out

# ======================================================================
# 识别小工具（开场和物体包装共用）：自带词表的开放词表检测、按框逐帧抠轮廓；结果按画面内容缓存
# ======================================================================
CACHE_DIR = os.path.expanduser('~/.cache/odd-vlog/openers')


def frames_key(frames, *extra):
    h = hashlib.md5()
    for f in frames[::max(1, len(frames) // 4)]: h.update(np.ascontiguousarray(f[::16, ::16]).tobytes())
    h.update(json.dumps([len(frames), extra], ensure_ascii=False).encode())
    return h.hexdigest()[:14]


def detect_frames(frames, vocab, conf=0.1):
    """每帧跑一次开放词表检测，返回 [[{label, box(0-1), conf}, ...], ...]；没装识别环境返回 None。"""
    if not perceive.available() or not frames: return None
    d = os.path.join(CACHE_DIR, 'det_' + frames_key(frames, vocab, conf)); out = d + '.json'
    imgs = [os.path.join(d, f'{i:03d}.jpg') for i in range(len(frames))]
    if not os.path.exists(out):
        os.makedirs(d, exist_ok=True)
        for p, f in zip(imgs, frames):
            cv2.imwrite(p, cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        perceive.run_jobs([dict(op='detect', images=imgs, out=out, vocab=list(vocab), conf=conf)], d)
    det = json.load(open(out))
    return [det.get(p, []) for p in imgs]


def segment_frames(frames, box):
    """第一帧给框（0-1 归一化），SAM2 逐帧抠这个物体，返回和输入帧同尺寸的 uint8 [帧, 高, 宽]（0/255）；失败返回 None。"""
    if not perceive.available() or not frames: return None
    d = os.path.join(CACHE_DIR, 'seg_' + frames_key(frames, [round(v, 4) for v in box])); npz = d + '.npz'
    if not os.path.exists(npz):
        os.makedirs(d, exist_ok=True); vid = os.path.join(d, 'v.mp4')
        fh, fw = frames[0].shape[:2]
        enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{fw}x{fh}',
                                '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', vid], stdin=subprocess.PIPE)
        for f in frames: enc.stdin.write(np.ascontiguousarray(f).tobytes())
        enc.stdin.close(); enc.wait()
        try: perceive.run_jobs([dict(op='track', video=vid, boxes=[box], out=npz)], d)
        except Exception: return None
    if not os.path.exists(npz): return None
    m = np.load(npz)['masks']
    if not len(m): return None
    m = m[0]
    if len(m) < len(frames): m = np.concatenate([m, np.repeat(m[-1:], len(frames) - len(m), 0)])
    return m


def box_in(a, b):
    """a 有多少比例落在 b 里。"""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))

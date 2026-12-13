"""看懂画面：开放词表物体检测、视频逐帧抠轮廓、深度估计。只负责识别和定位，不生成任何画面。

跑在 setup_vision.sh 装好的独立环境里（~/.cache/odd-vlog/venv），其他脚本通过 run_jobs() 调用，一次调用加载一次模型。
用法：
  <venv>/bin/python perceive.py warmup            下载并加载全部模型
  <venv>/bin/python perceive.py run jobs.json     批量执行任务
任务格式（jobs.json 是列表）：
  {"op": "detect", "images": [...], "out": "x.json", "vocab": [...可选]}
      → {图片路径: [{"label": 英文, "zh": 中文, "box": [x0,y0,x1,y1] 0-1 归一化, "conf": 置信度}]}
  {"op": "track", "video": "slot.mp4", "boxes": [[x0,y0,x1,y1], ...] 或 "points": [[x,y], ...] 归一化（第一帧）, "out": "m.npz"}
      → npz: masks uint8 [物体数, 帧数, 高, 宽]（0/255）
  {"op": "depth", "images": [...], "outs": [...png]}  → 灰度图，越亮越近
"""
import json, os, sys

ROOT = os.path.expanduser('~/.cache/odd-vlog')
MODELS = os.path.join(ROOT, 'models')
VENV_PY = os.path.join(ROOT, 'venv', 'bin', 'python')

# 英文提示词 → 中文名。包装规则（decorate）按中文名或英文名匹配。
VOCAB = {
    'person': '人', 'face': '脸', 'hand': '手', 'foot': '脚',
    'dog': '狗', 'cat': '猫', 'bird': '鸟', 'cow': '牛', 'sheep': '羊', 'horse': '马', 'duck': '鸭子', 'fish': '鱼',
    'milk tea cup': '奶茶杯', 'coffee cup': '咖啡杯', 'cup': '杯子', 'mug': '马克杯', 'bottle': '瓶子', 'can': '易拉罐',
    'cake': '蛋糕', 'ice cream': '冰淇淋', 'fruit': '水果', 'food': '食物', 'bread': '面包',
    'traffic light': '红绿灯', 'street sign': '路牌', 'stop sign': '禁令牌', 'shop sign': '招牌', 'neon sign': '霓虹招牌',
    'poster': '海报', 'billboard': '广告牌', 'screen': '屏幕', 'phone': '手机',
    'car': '汽车', 'bus': '公交车', 'truck': '卡车', 'train': '火车', 'tram': '电车', 'bicycle': '自行车',
    'motorcycle': '摩托车', 'boat': '船', 'airplane': '飞机',
    'flower': '花', 'plant': '植物', 'tree': '树', 'leaf': '叶子', 'tree trunk': '树干', 'pillar': '柱子',
    'lamp': '灯', 'street lamp': '路灯', 'light bulb': '灯泡',
    'toy': '玩具', 'plush toy': '毛绒玩偶', 'statue': '雕塑', 'balloon': '气球', 'umbrella': '伞', 'bag': '包',
    'shopping bag': '购物袋', 'book': '书', 'magazine': '杂志', 'ball': '球', 'record player': '唱片机',
    'plate': '盘子', 'round table': '圆桌', 'clock': '钟', 'window': '窗户', 'door': '门', 'bench': '长椅',
    'chair': '椅子', 'building': '建筑', 'tower': '塔', 'bridge': '桥', 'sun': '太阳', 'moon': '月亮', 'hat': '帽子',
}


def _device():
    import torch
    return 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')


_cache = {}


def detector(vocab):
    from ultralytics import YOLOWorld
    key = ('det', tuple(vocab))
    if key not in _cache:
        os.chdir(MODELS)
        m = YOLOWorld(os.path.join(MODELS, 'yolov8l-worldv2.pt'))
        m.set_classes(list(vocab))
        _cache[key] = m
    return _cache[key]


def op_detect(job):
    import cv2
    vocab = job.get('vocab') or list(VOCAB)
    m = detector(vocab)
    out = {}
    for p in job['images']:
        img = cv2.imread(p)
        h, w = img.shape[:2]
        r = m.predict(img, conf=job.get('conf', 0.15), imgsz=640, device=_device(), agnostic_nms=True, verbose=False)[0]
        objs = []
        for (x0, y0, x1, y1), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            lab = vocab[int(c)]
            objs.append(dict(label=lab, zh=VOCAB.get(lab, lab), box=[round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)],
                             conf=round(s, 3)))
        out[p] = sorted(objs, key=lambda o: -o['conf'])
    json.dump(out, open(job['out'], 'w'), ensure_ascii=False)


def op_track(job):
    import cv2, numpy as np
    from ultralytics.models.sam import SAM2VideoPredictor
    cap = cv2.VideoCapture(job['video'])
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    boxes = [[b[0] * w, b[1] * h, b[2] * w, b[3] * h] for b in job.get('boxes') or []]
    points = [[p[0] * w, p[1] * h] for p in job.get('points') or []]
    os.chdir(MODELS)
    pred = SAM2VideoPredictor(overrides=dict(conf=0.0, task='segment', mode='predict', imgsz=1024, save=False, verbose=False,
                                             model=os.path.join(MODELS, 'sam2.1_t.pt'), device=job.get('device', 'cpu')))
    nobj = len(boxes) + len(points)
    masks = np.zeros((nobj, n, h, w), np.uint8)
    prompt = dict(bboxes=boxes) if boxes else dict(points=points, labels=[1] * len(points))
    last = []                                         # 每个物体最近一次的蒙版，第一帧用提示框/提示点附近的区域
    for b in boxes:
        m = np.zeros((h, w), bool); m[int(b[1]):int(b[3]) + 1, int(b[0]):int(b[2]) + 1] = True; last.append(m)
    for p in points:
        m = np.zeros((h, w), bool); r_ = int(0.08 * w); m[max(0, int(p[1]) - r_):int(p[1]) + r_, max(0, int(p[0]) - r_):int(p[0]) + r_] = True; last.append(m)
    for i, r in enumerate(pred(source=job['video'], stream=True, **prompt)):
        if i >= n: break
        if r.masks is None: continue
        # 返回的蒙版不保证和物体一一对应（物体出画后会被删掉，后面的整体前移）：每帧按「和这个物体上一帧蒙版最重合」认回各自的物体
        md = r.masks.data.cpu().numpy() > 0.5
        if md.shape[1:] != (h, w):
            md = np.stack([cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0 for m in md]) if len(md) else md
        sc = r.boxes.conf.cpu().numpy() if r.boxes is not None and len(r.boxes) == md.shape[0] else np.ones(md.shape[0])
        cand = [j for j in range(md.shape[0]) if sc[j] >= 0.25 and md[j].any()]
        pairs = []
        for k in range(nobj):
            for j in cand:
                inter = np.logical_and(last[k], md[j]).sum()
                if inter: pairs.append((inter / np.logical_or(last[k], md[j]).sum(), k, j))
        used_k, used_j = set(), set()
        for iou, k, j in sorted(pairs, reverse=True):
            if k in used_k or j in used_j or iou < 0.05: continue
            used_k.add(k); used_j.add(j)
            masks[k, i] = md[j] * 255; last[k] = md[j]
        # 出画又回来的物体和上一帧蒙版不重合：剩下没被认领的蒙版只可能属于没认上的物体，按原顺序依次给它们
        for k, j in zip([k for k in range(nobj) if k not in used_k], [j for j in cand if j not in used_j]):
            masks[k, i] = md[j] * 255; last[k] = md[j]
    np.savez_compressed(job['out'], masks=masks)


def op_depth(job):
    from PIL import Image
    from transformers import pipeline
    if 'depth' not in _cache:
        os.environ.setdefault('HF_HOME', os.path.join(ROOT, 'hf'))
        _cache['depth'] = pipeline('depth-estimation', model='depth-anything/Depth-Anything-V2-Small-hf', device=_device())
    for p, o in zip(job['images'], job['outs']):
        im = Image.open(p).convert('RGB')
        d = _cache['depth'](im)['depth'].resize(im.size)
        d.save(o)


def run_jobs(jobs, tmp):
    """供系统 Python 调用：把任务写成 json，用识别环境的 Python 跑。没装识别环境时返回 False。"""
    import subprocess
    if not os.path.exists(VENV_PY): return False
    jp = os.path.join(tmp, '_perceive_jobs.json')
    json.dump(jobs, open(jp, 'w'), ensure_ascii=False)
    subprocess.run([VENV_PY, os.path.abspath(__file__), 'run', jp], check=True)
    return True


def available():
    return os.path.exists(VENV_PY)


if __name__ == '__main__':
    os.environ.setdefault('HF_HOME', os.path.join(ROOT, 'hf'))
    cmd = sys.argv[1]
    if cmd == 'warmup':
        import numpy as np, cv2, tempfile
        os.makedirs(MODELS, exist_ok=True)
        d = tempfile.mkdtemp()
        img = os.path.join(d, 'a.jpg'); cv2.imwrite(img, np.full((64, 64, 3), 128, np.uint8))
        op_detect(dict(images=[img], out=os.path.join(d, 'a.json')))
        op_depth(dict(images=[img], outs=[os.path.join(d, 'a.png')]))
        os.chdir(MODELS)
        from ultralytics import SAM
        SAM(os.path.join(MODELS, 'sam2.1_t.pt'))
        print('warmup ok')
    elif cmd == 'run':
        here = os.getcwd()
        for job in json.load(open(sys.argv[2])):
            os.chdir(here)
            {'detect': op_detect, 'track': op_track, 'depth': op_depth}[job['op']](job)

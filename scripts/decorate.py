"""第 3 步：按素材的真实内容自动加贴纸和描边。

用法：python3 decorate.py <工作目录> [--max 6]

做法（全部是代码 + 本机识别，结果可复现）：
1. 每个镜头位按计划的入点和裁切抽一帧，交给 macOS Vision 识别：人脸、人体、猫狗、显眼物体、文字、场景标签，并抠出主体蒙版；
2. 把识别结果整理成结构化的主体清单（类型、头顶位置、大小、蒙版），存 <工作目录>/detect/subjects.json；
3. 按规则挑出要装饰的镜头位：模板标过装饰的节拍优先，每条 3-6 处，相邻至少隔 2 个镜头位，快闪/便签/片名位不加；
4. 按主体类型选装饰：人 → 头顶情绪符号；猫狗 → 放射线/光环/问号；车 → 卡通眼；轮廓清楚的物体或宠物 → 白色虚线描边或白边抠图贴纸弹出；
   位置放在主体头顶或上沿，大小跟主体宽度走，渲染时跟随主体移动。
标了 "manual": true 的装饰是 Agent 或用户手动定的，不会被覆盖。
"""
import argparse, json, os, shutil, subprocess, sys
import numpy as np
from PIL import Image
from common import SKILL, load_json, save_json, load_template
from render import decode_slot

VISION_SRC = os.path.join(SKILL, 'scripts', 'vision', 'odd_vision.swift')
VISION_BIN = os.path.join(SKILL, 'scripts', 'bin', 'odd_vision')
DW, DH = 540, 720

PERSON_KINDS = ['scribble', 'anger', 'sweat', 'question']
PET_KINDS = ['burst_lines', 'halo_stars', 'question', 'qqq']
OBJECT_KINDS = ['burst_lines', 'white_ticks', 'question']
VEHICLE_LABELS = ('vehicle', 'car', 'bus', 'train', 'truck', 'motorcycle', 'bicycle', 'conveyance', 'automobile', 'tram')
SCENERY_LABELS = ('sky', 'outdoor', 'grass', 'land', 'structure', 'building', 'cloudy', 'blue_sky', 'tree', 'plant', 'water',
                  'road', 'street', 'interior_room', 'wall', 'floor', 'textile', 'material', 'scenery')
CUP_LABELS =('cup', 'mug', 'beverage', 'drink', 'coffee', 'tea', 'bottle', 'box', 'package')


def ensure_vision():
    if not os.path.exists(VISION_BIN) or os.path.getmtime(VISION_BIN) < os.path.getmtime(VISION_SRC):
        os.makedirs(os.path.dirname(VISION_BIN), exist_ok=True)
        subprocess.run(['swiftc', '-O', VISION_SRC, '-o', VISION_BIN], check=True)


def detect(ddir, imgs):
    """Mac 上用系统自带的 Vision（更准、免下载）；Linux用 mediapipe + rembg。可用 ODD_DETECT=vision|python 强制指定。"""
    backend = os.environ.get('ODD_DETECT') or ('vision' if sys.platform == 'darwin' and shutil.which('swiftc') else 'python')
    if backend == 'vision':
        ensure_vision()
        subprocess.run([VISION_BIN, ddir] + imgs, check=True, capture_output=True)
    else:
        subprocess.run([sys.executable, os.path.join(SKILL, 'scripts', 'detect_py.py'), ddir] + imgs, check=True)
    return backend


def mask_stats(path):
    m = np.array(Image.open(path).convert('L').resize((DW, DH))) > 127
    area = m.mean()
    if area == 0: return None
    ys, xs = np.nonzero(m)
    edge = (m[0].mean() + m[-1].mean() + m[:, 0].mean() + m[:, -1].mean()) / 4
    return dict(area=float(area), bbox=[xs.min() / DW, ys.min() / DH, (xs.max() - xs.min()) / DW, (ys.max() - ys.min()) / DH],
                edge=float(edge), top=[float(xs[ys == ys.min()].mean() / DW), float(ys.min() / DH)])


def subjects_of(det):
    """把 Vision 的原始识别结果整理成主体清单，按优先级排序：人 > 猫狗 > 车 > 物体。"""
    labels = [l['id'] for l in det.get('labels', [])]
    out = []
    faces = det.get('faces', [])
    for h in det.get('humans', []):
        x, y, w, hh = h['bbox']
        if w * hh < 0.01: continue
        face = next((f for f in faces if x - 0.02 <= f['bbox'][0] <= x + w and y - 0.05 <= f['bbox'][1] <= y + hh * 0.5), None)
        if face:
            fx, fy, fw, fh = face['bbox']; head = [fx + fw / 2, fy]; size = fw * 2.2
        else:
            head = [x + w / 2, max(0.0, y)]; size = w * 0.8
        out.append(dict(type='person', head=head, size=size, bbox=h['bbox'], conf=h['conf'], area=w * hh))
    for a in det.get('animals', []):
        x, y, w, hh = a['bbox']
        out.append(dict(type='pet', label=a['label'], head=[x + w / 2, y], size=w * 0.8, bbox=a['bbox'], conf=a['conf'], area=w * hh))
    inst = []
    for i in det.get('instances', []):
        st = mask_stats(i['mask'])
        if st and 0.01 < st['area'] < 0.55: inst.append(dict(mask=i['mask'], **st))
    inst.sort(key=lambda s: -s['area'])
    scenery = bool(labels) and labels[0] in SCENERY_LABELS
    vehicle = any(l in VEHICLE_LABELS for l in labels[:4])
    if not out and inst and not scenery:
        s = inst[0]
        if s['bbox'][2] * s['bbox'][3] < 0.5:
            out.append(dict(type='vehicle' if vehicle else 'object', head=s['top'], size=s['bbox'][2] * 0.8, bbox=s['bbox'],
                            conf=0.6, area=s['area']))
    if not out and not scenery:
        for s in det.get('salient', [])[:1]:
            x, y, w, hh = s['bbox']
            if 0.02 < w * hh < 0.45:
                out.append(dict(type='vehicle' if vehicle else 'object', head=[x + w / 2, y], size=w * 0.8, bbox=s['bbox'],
                                conf=s['conf'], area=w * hh))
    # 主体蒙版：轮廓清楚（不贴边、大小适中）才能描边/抠贴纸
    for s in out:
        m = next((i for i in inst if abs(i['bbox'][0] - s['bbox'][0]) < 0.15 and abs(i['bbox'][1] - s['bbox'][1]) < 0.2), inst[0] if inst else None)
        if m and m['edge'] < 0.08 and 0.02 < m['area'] < 0.4:
            s['mask'] = m['mask']; s['mask_area'] = m['area']
    return dict(subjects=out, labels=labels[:6], text=[t['string'] for t in det.get('text', [])][:5])


FOOD_LABELS = ('food', 'dessert', 'fruit', 'cup', 'mug', 'beverage', 'drink', 'coffee', 'tea', 'bowl', 'bottle', 'tableware',
               'baked_goods', 'ice_cream', 'cake', 'bread', 'matcha')
SPEECH = {'cat': '喵~', 'feline': '喵~', 'kitten': '喵~', 'dog': '汪!', 'puppy': '汪!', 'cow': '哞~', 'cattle': '哞~',
          'livestock': '哞~', 'sheep': '咩~', 'bird': '啾~', 'duck': '嘎~'}
# 每个模板装饰多少处：按原片数出来的密度（ODD 便签快闪原片 9 处）略多一点，宁可多一处让 Agent 删
BUDGET = {'note-flash': 10, 'beat-relay': 10, 'city-ring': 7, 'city-collage': 7, 'summer-pov': 7, 'winter-player': 5}
POOLS = {
    'person': ['sparkles', 'scribble', 'hearts', 'question', 'burst_lines', 'sweat', 'anger'],
    'pet': ['burst_lines', 'speech', 'halo_stars', 'hearts', 'qqq'],
    'food': ['kaomoji', 'sparkles', 'burst_lines'],
    'object': ['white_ticks', 'sparkles', 'question', 'burst_lines'],
    'vehicle': ['cartoon_eyes'],
}


def scene_of(img_path):
    """代码量画面：天空占比和位置、太阳（画面里最亮的一小团）位置。用来给风景镜头加云朵、太阳。"""
    import cv2
    im = cv2.imread(img_path); h, w = im.shape[:2]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    tex = cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_32F)
    smooth = cv2.blur(np.abs(tex), (15, 15)) < 6
    sky = (((H >= 90) & (H <= 130) & (S > 35) & (V > 90)) | ((V > 150) & (S < 45)) | ((H < 25) & (S > 60) & (V > 130))) & smooth
    top = sky[: int(h * 0.4)]
    out = dict(sky=float(top.mean()))
    if out['sky'] > 0.35:
        ys, xs = np.nonzero(top)
        out['sky_at'] = [round(float(np.median(xs)) / w, 3), round(float(np.percentile(ys, 40)) / h, 3)]
    # 太阳 = 这一帧里最亮的一小团（帧已经调过色、高光被压暗，所以按本帧自己的最亮值算门槛）；白太阳或日落的橙黄太阳
    thr = max(170, float(V.max()) - 6)
    bright = ((V >= thr) & ((S < 110) | (H < 35))).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(bright)
    best = None
    for k in range(1, n):
        area = st[k, cv2.CC_STAT_AREA] / (w * h)
        bw, bh = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
        if 0.00005 < area < 0.02 and 0.5 < bw / max(bh, 1) < 2 and cen[k][1] < h * 0.75:
            if best is None or area > best[0]: best = (area, cen[k])
    if best and out['sky'] > 0.3:            # 没有天空的画面里最亮的点多半是反光，不是太阳
        out['sun_at'] = [round(float(best[1][0]) / w, 3), round(float(best[1][1]) / h, 3)]
    return out


def kind_of(sub, labels):
    if sub['type'] in ('object', 'vehicle') and any(l in FOOD_LABELS for l in labels[:4]): return 'food'
    if sub['type'] == 'object' and any(l in VEHICLE_LABELS for l in labels[:4]): return 'vehicle'
    return sub['type']


def pick_kind(cat, sub, used, counters, outline_quota):
    """按主体类别轮换贴纸种类；有完整轮廓的宠物/物体优先描边，人优先抠成白边贴纸（各有名额）。"""
    if sub.get('mask') and cat in ('pet', 'object', 'food') and used.count('dashed_outline') < outline_quota:
        return 'dashed_outline'
    if sub.get('mask') and cat == 'person' and used.count('cutout_pop') < outline_quota:
        return 'cutout_pop'
    pool = POOLS.get(cat, POOLS['object'])
    k = counters.get(cat, 0); counters[cat] = k + 1
    for j in range(len(pool)):
        cand = pool[(k + j) % len(pool)]
        if cand not in used[-2:]: return cand
    return pool[k % len(pool)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work'); ap.add_argument('--max', type=int, default=None)
    a = ap.parse_args()
    plan_p = os.path.join(a.work, 'edit_plan.json')
    plan = load_json(plan_p)
    tpl = load_template(plan['template'])
    foot = {c['id']: c for c in load_json(os.path.join(a.work, 'footage.json'))['clips']}
    ddir = os.path.join(a.work, 'detect'); os.makedirs(ddir, exist_ok=True)
    ps = {s['i']: s for s in plan['slots']}

    imgs = []
    for s in tpl['slots']:
        p = ps[s['i']]
        fr = decode_slot(foot[p['clip']], p['in'] + 0.1, 1, p.get('crop', [0.5, 0.45]), p.get('zoom', 1.0), tpl['look'], DW, DH)[0]
        path = os.path.join(ddir, f"slot{s['i']:02d}.png"); Image.fromarray(fr).save(path); imgs.append(path)
    backend = detect(ddir, imgs)

    subjects = {}
    for s, img in zip(tpl['slots'], imgs):
        det = load_json(os.path.join(ddir, f"slot{s['i']:02d}.json"))
        subjects[s['i']] = dict(subjects_of(det), scene=scene_of(img))
    save_json(subjects, os.path.join(ddir, 'subjects.json'))

    # 挑装饰位：普通/收尾位、时长 ≥ 0.4 秒，识别到主体或者有天空/太阳；不连续三个镜头都加
    budget = a.max or BUDGET.get(plan['template'], 8)
    def score(s):
        info = subjects[s['i']]
        if info['subjects']:
            sub = info['subjects'][0]
            sc_ = {'person': 3, 'pet': 3.2, 'vehicle': 2.2}.get(sub['type'], 1.6) + (0.5 if sub.get('mask') else 0) + min(sub['area'], 0.3)
        elif info['scene'].get('sun_at'): sc_ = 2.0
        elif info['scene'].get('sky_at'): sc_ = 1.0
        else: return None
        return sc_ + (1.0 if s.get('cue') else 0)
    cands = [(score(s), s['i']) for s in tpl['slots'] if s['role'] in ('normal', 'end') and s['dur'] >= 0.4]
    chosen = []
    for sc_, i in sorted((c for c in cands if c[0] is not None), reverse=True):
        if len(chosen) >= budget: break
        if (i - 1 in chosen and i - 2 in chosen) or (i + 1 in chosen and i + 2 in chosen) or (i - 1 in chosen and i + 1 in chosen):
            continue
        chosen.append(i)
    chosen.sort()

    outline_quota = 1 if budget <= 7 else 2
    used, counters, report = [], {}, []
    for i in sorted(ps):
        p = ps[i]
        manual = [o for o in p.get('overlays', []) if o.get('manual')]
        p['overlays'] = manual
        if i not in chosen or manual: continue
        info = subjects[i]; sc = info['scene']
        items = []
        if info['subjects']:
            sub = info['subjects'][0]
            cat = kind_of(sub, info['labels'])
            kind = pick_kind(cat, sub, used, counters, outline_quota)
            scale = round(float(np.clip(sub['size'] * 1080 / 170, 0.8, 1.8)), 2)
            o = dict(kind=kind, t=0.1, track=True, scale=scale, subject=cat)
            x, y, w, h = sub['bbox']
            if kind in ('dashed_outline', 'cutout_pop'):
                o['mask'] = sub['mask']; o['at'] = [round(x + w / 2, 3), round(y + h / 2, 3)]; o.pop('scale')
            elif kind in ('cartoon_eyes', 'kaomoji'):
                o['at'] = [round(x + w / 2, 3), round(y + h * (0.42 if kind == 'cartoon_eyes' else 0.5), 3)]
                o['scale'] = round(float(np.clip(w * 1080 / (420 if kind == 'cartoon_eyes' else 260), 0.5, 1.6)), 2)
            elif kind == 'sparkles':
                o['at'] = [round(x + w / 2, 3), round(y + min(h, 0.3) * 0.4, 3)]; o['scale'] = max(o['scale'], 1.2)
            elif kind == 'hearts':
                o['at'] = [round(sub['head'][0], 3), round(max(0.04, sub['head'][1] - 0.01), 3)]; o['scale'] = max(o['scale'], 1.2)
            elif kind == 'speech':
                lab = sub.get('label', '').lower()
                o['text'] = next((v for k_, v in SPEECH.items() if k_ in lab or k_ in info['labels'][:5]), '哇~')
                o['at'] = [round(min(0.85, x + w * 0.85), 3), round(max(0.08, y - 0.04), 3)]
            else:
                o['at'] = [round(sub['head'][0], 3), round(max(0.04, sub['head'][1] - 0.01), 3)]
            items.append(o)
            if cat == 'vehicle':
                items.append(dict(kind='speed_lines', t=0.1, track=True, scale=1.0, at=[round(max(0.1, x - 0.02), 3), round(y + h * 0.5, 3)],
                                  subject=cat))
        main_living = bool(info['subjects']) and info['subjects'][0]['type'] in ('person', 'pet')
        if sc.get('sun_at') and 'sun_rays' not in used[-3:] and not main_living:     # 人像里的亮点多半是窗户反光
            items.append(dict(kind='sun_rays', t=0.12, track=True, scale=1.2, at=sc['sun_at'], subject='sun'))
        elif not items and sc.get('sky_at'):
            items.append(dict(kind='clouds', t=0.1, track=False, scale=1.6, at=sc['sky_at'], subject='sky'))
        for o in items:
            used.append(o['kind']); p['overlays'].append(o)
        report.append(f"#{i} {' + '.join(o['kind'] + ('(' + o['text'] + ')' if o.get('text') else '') for o in items)}"
                      f"（{'、'.join(info['labels'][:3])}）")

    # 下一镜预告（city-collage 的 pip_preview）：用下一镜主体的抠图
    for s in tpl['slots']:
        if s.get('cue') == 'pip_preview':
            nxt = subjects.get(s['i'] + 1, {}).get('subjects', [])
            m = next((x for x in nxt if x.get('mask')), None)
            if m: ps[s['i']]['pip_mask'] = m['mask']

    save_json(plan, plan_p)
    print(f'识别（{backend}）完成，装饰 {len(report)} 个镜头位（目标 {budget}）：')
    print('\n'.join(report) if report else '（没有识别到适合装饰的主体）')
    print(f'主体清单：{ddir}/subjects.json')


if __name__ == '__main__':
    main()

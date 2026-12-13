"""素材场景归组：同一地点、同一时段拍的几段素材算一个场景，一条片子里一个场景只用一次。

用法：python3 scene_group.py <素材库目录> [--meters 200] [--minutes 20]
产出：<素材库目录>/scenes.json = {"scenes": {场景 id: [素材 id, ...]}, "clip_scene": {素材 id: 场景 id}, "why": {素材 id: 归组依据}}

怎么判（全是代码算）：
  1 读手机视频自带的拍摄时间（com.apple.quicktime.creationdate，没有就用 creation_time）和 GPS（ISO6709）。
  2 两段素材都有 GPS：相距 ≤ meters 米且拍摄时间相差 ≤ minutes 分钟 → 同场景。
  3 至少一段没有 GPS：拍摄时间相差 ≤ minutes 分钟、且两段的画面颜色分布相近（中间帧色彩直方图相关 ≥ 0.6）→ 同场景。
  4 AI 镜头（footage.json 里有 source）和来源素材同场景；完全没有拍摄时间的素材（AI 镜头、网上下载的）和画面颜色分布
    很像（相关 ≥ 0.8）的素材同场景。
  5 连通的归成一组（A 和 B 同场景、B 和 C 同场景 → A、B、C 一组）。
"""
import argparse, json, math, os, re, subprocess, sys
from datetime import datetime, timezone
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_json, save_json


def _meta(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format_tags', '-of', 'json', path], capture_output=True, text=True)
    tags = json.loads(r.stdout or '{}').get('format', {}).get('tags', {})
    ts = tags.get('com.apple.quicktime.creationdate') or tags.get('creation_time')
    t = None
    if ts:
        s = re.sub(r'([+-]\d\d)(\d\d)$', r'\1:\2', ts.replace('Z', '+00:00'))
        try: t = datetime.fromisoformat(s).astimezone(timezone.utc).timestamp()
        except ValueError: t = None
    g = None
    loc = tags.get('com.apple.quicktime.location.ISO6709')
    m = re.match(r'([+-]\d+\.\d+)([+-]\d+\.\d+)', loc or '')
    if m: g = (float(m.group(1)), float(m.group(2)))
    return t, g


def _meters(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371000 * 2 * math.asin(math.sqrt(h))


def _hist(c):
    src = c.get('proxy') if c.get('proxy') and os.path.exists(c['proxy']) else c['path']
    cap = cv2.VideoCapture(src)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    hs = []
    for f in (0.25, 0.5, 0.75):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * f))
        ok, im = cap.read()
        if not ok: continue
        hsv = cv2.cvtColor(cv2.resize(im, (160, 160)), cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [12, 6, 6], [0, 180, 0, 256, 0, 256])
        hs.append(cv2.normalize(h, h).flatten())
    cap.release()
    return np.mean(hs, axis=0).astype('float32') if hs else None


def group(lib, meters=200, minutes=20):
    clips = load_json(os.path.join(lib, 'footage.json'))['clips']
    ids = [c['id'] for c in clips]
    meta = {c['id']: _meta(c['path']) for c in clips}
    hist = {}
    parent = {i: i for i in ids}
    why = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    def join(a, b, reason):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
        why.setdefault(b, []).append(f'{a}：{reason}')

    for c in clips:
        if c.get('source') in parent: join(c['source'], c['id'], 'AI 镜头的来源素材')
    def h(k):
        if k not in hist: hist[k] = _hist(next(c for c in clips if c['id'] == k))
        return hist[k]

    def corr(a, b):
        return -1.0 if h(a) is None or h(b) is None else float(cv2.compareHist(h(a), h(b), cv2.HISTCMP_CORREL))

    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            (ta, ga), (tb, gb) = meta[a], meta[b]
            if ta is None or tb is None:
                if (ta is None) != (tb is None) or ta is None:
                    r = corr(a, b)
                    if r >= 0.8: join(a, b, f'没有拍摄时间、画面颜色很像（{r:.2f}）')
                continue
            dt = abs(ta - tb) / 60
            if dt > minutes: continue
            if ga and gb:
                d = _meters(ga, gb)
                if d <= meters: join(a, b, f'相距 {d:.0f} 米、相隔 {dt:.0f} 分钟')
            else:
                r = corr(a, b)
                if r >= 0.6: join(a, b, f'相隔 {dt:.0f} 分钟、画面颜色相近（{r:.2f}）')
    scenes = {}
    for i in ids: scenes.setdefault(find(i), []).append(i)
    clip_scene = {i: f'S{find(i)}' for i in ids}
    out = dict(scenes={f'S{k}': v for k, v in sorted(scenes.items())}, clip_scene=clip_scene,
               why={k: v for k, v in why.items()}, meters=meters, minutes=minutes)
    save_json(out, os.path.join(lib, 'scenes.json'))
    return out


def load_scenes(lib):
    """{素材 id: 场景 id}；没有 scenes.json 时先建。"""
    p = os.path.join(lib, 'scenes.json')
    return (load_json(p) if os.path.exists(p) else group(lib))['clip_scene']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('lib')
    ap.add_argument('--meters', type=float, default=200)
    ap.add_argument('--minutes', type=float, default=20)
    a = ap.parse_args()
    out = group(a.lib, a.meters, a.minutes)
    multi = {k: v for k, v in out['scenes'].items() if len(v) > 1}
    print(f'{len(out["clip_scene"])} 段素材 → {len(out["scenes"])} 个场景，其中 {len(multi)} 个场景有多段：')
    for k, v in multi.items():
        print(f'  {k}: {" ".join(v)}  ', '；'.join(r for c in v[1:] for r in out['why'].get(c, [])))


if __name__ == '__main__':
    main()

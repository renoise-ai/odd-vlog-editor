"""素材档案：每段素材按 2 秒一段记下画面内容、情绪、意象和适合挂的包装，编排器（orchestrate.py）只读这些字段打分。

判定分层：能用代码算的（物体在哪、动多快、事件时刻、场景归组）在素材索引和 scenes.json 里；
这里只放看画面才判得了的语义，由看帧的 Agent 一次判成受控字段，代码校验，下游不再即席重判。

用法：
  python3 profile_footage.py sheets <素材库目录> [--only C01,C02]   出每段素材的密集抽帧图（每 0.5 秒一帧，标秒数，框出默认 3:4 裁切）
                                                                    和代码算的事件摘要，放在 <素材库>/profile/sheets/
  python3 profile_footage.py check <素材库目录>                      校验 <素材库>/profile/<素材 id>.json，打印不合法的字段
  python3 profile_footage.py merge <素材库目录>                      合并成 <素材库>/footage_profile.json（只收校验通过的）

档案格式（每段素材一个文件 profile/<素材 id>.json）：
{"clip": "C25", "summary": "一句话",
 "segments": [{"t0": 0, "t1": 2, "action": "发生了什么", "subject": SUBJECT 之一, "shot": SHOT 之一, "light": LIGHT 之一,
               "place": PLACE 之一, "mood": [MOOD 1-2 个], "energy": 0-3, "imagery": [IMAGERY 若干], "quality": 0-3}],
 "fits": [{"pkg": PKG 之一, "score": 0-3, "t0": 秒, "t1": 秒, "at": 关键时刻秒（可选）, "target": "贴在什么上（英文检测词）",
           "variant": "D10/D11 的符号、D1 的变体（可选）", "why": "为什么合适", "avoid": "要避开的东西（可选）"}],
 "avoid": [{"t0": 秒, "t1": 秒, "what": "画面里不能被包装压住的东西，例如杯身手写字、人脸"}]}
energy：0 几乎不动 / 1 缓慢 / 2 明显动作 / 3 激烈动作或强冲击；quality：0 废片（糊、黑、遮挡）/ 1 勉强 / 2 正常 / 3 很好看。
fits 只写 score ≥ 1 的；3 = 素材里有原片同款动机（真打中、真被踢飞、真有手机屏幕），2 = 有合理替身，1 = 能贴但牵强。
"""
import argparse, glob, json, os, sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_json, save_json, find_font

SUBJECT = ['人', '多人', '情侣', '人群', '狗', '猫', '其他动物', '物体', '食物饮品', '车船飞机', '建筑', '风景']
SHOT = ['特写', '近景', '中景', '远景', '第一人称', '俯拍', '航拍']
LIGHT = ['日出', '白天', '黄昏', '夜晚', '室内']
PLACE = ['海边', '沙滩', '湖边', '河边', '山', '雪山', '街道', '城市地标', '公园草地', '乡野', '家里', '店里', '美术馆', '球场',
         '交通工具里', '空中', '其他']
MOOD = ['温柔', '欢快', '热闹', '安静', '孤独', '怀旧', '浪漫', '搞怪', '壮阔']
IMAGERY = ['雨', '雪', '冷', '海', '水', '风', '日落', '夕阳', '月亮', '夜景', '灯光', '烟花', '花', '树', '叶子', '草地', '山', '雪山',
           '天空', '云', '阳光', '街道', '路', '车', '火车', '船', '飞机', '桥', '城市', '人群', '情侣', '朋友', '家人', '宠物', '动物',
           '奔跑', '走路', '跳舞', '拥抱', '牵手', '挥手', '回头', '笑', '鬼脸', '喝东西', '吃东西', '音乐', '演出', '等待', '告别',
           '远方', '旅行', '窗', '镜子', '背影', '独处', '冬天', '秋天', '夏天', '春天', '雕塑', '艺术', '甜', '玩耍', '打闹', '自由', '思念']
# 包装编号：和 orchestrate.REQ 的键一致，外加需要主体的转场
PKG = ['A3', 'A4', 'A5', 'A5hit', 'A6', 'A6sign', 'A7', 'A8', 'A8b', 'A9', 'A10', 'A11',
       'B12', 'B13', 'B14', 'B15', 'B16', 'B21',
       'C1', 'C2', 'C3', 'C5', 'C6', 'C7', 'C8',
       'D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'D8', 'D9', 'D10', 'D11', 'D12']
VARIANT = {'D10': ['question', 'sweat', 'emph', 'thought', 'flowers', 'kick'],
           'D11': ['question', 'zzz', 'dizzy', 'hearts', 'hit', 'emph'],
           'D1': ['kawaii', 'cry', 'xd', 'wow', 'angry', 'duo', 'rim', 'burst'],
           'D5': ['cover', 'lines']}
STEP, COLS, PER = 0.5, 6, 24     # 每 0.5 秒一帧，6 列，每页 24 帧


def _crop_rect(w, h, cx=0.5, cy=0.45):
    """默认 3:4 裁切（和 render.crop_box 一样）在原画面里的位置。"""
    if w / h > 3 / 4:
        cw, ch = h * 3 / 4, h
    else:
        cw, ch = w, w * 4 / 3
    x0 = min(max(cx * w - cw / 2, 0), w - cw); y0 = min(max(cy * h - ch / 2, 0), h - ch)
    return x0, y0, x0 + cw, y0 + ch


def _events_text(lib, cid):
    p = os.path.join(lib, 'index', f'{cid}.json')
    if not os.path.exists(p): return '（没有素材索引）'
    idx = load_json(p)
    n = max(1, len(idx['t']))
    cnt = {}
    for fr in idx['dets']:
        for lab in {d['label'] for d in fr if d['conf'] >= 0.3}: cnt[lab] = cnt.get(lab, 0) + 1
    seen = '、'.join(f'{k} {v / n:.0%}' for k, v in sorted(cnt.items(), key=lambda x: -x[1])[:14])
    evs = []
    for tr in idx['tracks']:
        for e in tr['events']:
            if e['kind'] in ('enter', 'exit') and 'with' not in e: continue
            who = e.get('with') or e.get('on') or ''
            evs.append((e['t'], f"{e['t']:.1f}s {tr['label']} {e['kind']}" + (f"（{'被' if 'with' in e else '打'}{who}）" if who else '')))
    st = '；'.join(f"{s['t0']:.1f}-{s['t1']:.1f}s {s['who']} {s['kind']}" for s in idx.get('state', []))
    ev = '；'.join(x for _, x in sorted(evs)[:30])
    return f'检测到的物体（出现时间占比）：{seen}\n代码算的事件：{ev or "无"}\n主体状态：{st or "无"}'


def sheets(lib, only=None):
    foot = load_json(os.path.join(lib, 'footage.json'))['clips']
    out = os.path.join(lib, 'profile', 'sheets'); os.makedirs(out, exist_ok=True)
    font = ImageFont.truetype(find_font('PingFang.ttc', 'Arial Unicode.ttf', '*.ttc'), 22)
    for c in foot:
        if only and c['id'] not in only: continue
        src = c['proxy'] if c.get('proxy') and os.path.exists(c['proxy']) else c['path']
        cap = cv2.VideoCapture(src)
        fps = cap.get(cv2.CAP_PROP_FPS) or 10
        frames = []
        t = 0.0
        while t < c['duration'] - 0.05:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
            ok, im = cap.read()
            if not ok: break
            frames.append((t, im)); t += STEP
        cap.release()
        if not frames: continue
        h0, w0 = frames[0][1].shape[:2]
        tw = 200 if h0 >= w0 else 300
        th = int(tw * h0 / w0)
        r = _crop_rect(w0, h0)
        pages = [frames[i:i + PER] for i in range(0, len(frames), PER)]
        for pi, pg in enumerate(pages):
            rows = (len(pg) + COLS - 1) // COLS
            sheet = Image.new('RGB', (COLS * tw, rows * (th + 26)), 'white')
            d = ImageDraw.Draw(sheet)
            for k, (tt, im) in enumerate(pg):
                x, y = (k % COLS) * tw, (k // COLS) * (th + 26)
                cv2.rectangle(im, (int(r[0]), int(r[1])), (int(r[2]) - 1, int(r[3]) - 1), (0, 255, 255), max(2, w0 // 120))
                sheet.paste(Image.fromarray(cv2.cvtColor(cv2.resize(im, (tw, th)), cv2.COLOR_BGR2RGB)), (x, y + 26))
                d.text((x + 4, y + 1), f'{tt:.1f}s', fill='black', font=font)
            sheet.save(os.path.join(out, f'{c["id"]}_{pi + 1}.jpg'), quality=82)
        open(os.path.join(out, f'{c["id"]}.txt'), 'w').write(
            f'{c["id"]}，时长 {c["duration"]:.1f} 秒，{w0}×{h0}，共 {len(pages)} 页抽帧（黄框 = 成片默认看到的 3:4 范围，编排时可以左右上下挪）\n'
            + _events_text(lib, c['id']) + '\n')
        print(c['id'], len(pages), '页', flush=True)


def _bad(p):
    """返回不合法字段的说明列表。"""
    errs = []
    try: j = load_json(p)
    except Exception as e: return [f'读不了：{e}']
    dur = None
    for s in j.get('segments', []):
        for k, voc in (('subject', SUBJECT), ('shot', SHOT), ('light', LIGHT), ('place', PLACE)):
            if s.get(k) not in voc: errs.append(f'segment {s.get("t0")} {k}={s.get(k)!r} 不在词表')
        for m in s.get('mood', []):
            if m not in MOOD: errs.append(f'segment {s.get("t0")} mood={m!r} 不在词表')
        for m in s.get('imagery', []):
            if m not in IMAGERY: errs.append(f'segment {s.get("t0")} imagery={m!r} 不在词表')
        for k in ('energy', 'quality'):
            if s.get(k) not in (0, 1, 2, 3): errs.append(f'segment {s.get("t0")} {k}={s.get(k)!r} 要 0-3')
        if not (isinstance(s.get('t0'), (int, float)) and isinstance(s.get('t1'), (int, float)) and s['t1'] > s['t0']):
            errs.append(f'segment 时间不对：{s.get("t0")}-{s.get("t1")}')
    if not j.get('segments'): errs.append('没有 segments')
    for f in j.get('fits', []):
        if f.get('pkg') not in PKG: errs.append(f'fit pkg={f.get("pkg")!r} 不在包装表')
        if f.get('score') not in (1, 2, 3): errs.append(f'fit {f.get("pkg")} score={f.get("score")!r} 要 1-3')
        v = f.get('variant')
        if v and f.get('pkg') in VARIANT and v not in VARIANT[f['pkg']]: errs.append(f'fit {f["pkg"]} variant={v!r} 不在 {VARIANT[f["pkg"]]}')
        if not (isinstance(f.get('t0'), (int, float)) and isinstance(f.get('t1'), (int, float)) and f['t1'] > f['t0']):
            errs.append(f'fit {f.get("pkg")} 时间不对')
        if f.get('at') is not None and not isinstance(f['at'], (int, float)): errs.append(f'fit {f.get("pkg")} at={f["at"]!r} 要是秒数')
    return errs


def check(lib):
    bad = 0
    for p in sorted(glob.glob(os.path.join(lib, 'profile', '*.json'))):
        e = _bad(p)
        if e:
            bad += 1; print(os.path.basename(p), '；'.join(e[:8]))
    print('不合法文件数：', bad)
    return bad


def merge(lib):
    out, miss = {}, []
    foot = [c['id'] for c in load_json(os.path.join(lib, 'footage.json'))['clips']]
    for cid in foot:
        p = os.path.join(lib, 'profile', f'{cid}.json')
        if os.path.exists(p) and not _bad(p): out[cid] = load_json(p)
        else: miss.append(cid)
    save_json(out, os.path.join(lib, 'footage_profile.json'))
    print(f'合并 {len(out)} 段', ('，缺 / 不合法：' + ' '.join(miss)) if miss else '')


def load_profile(lib):
    p = os.path.join(lib, 'footage_profile.json')
    return load_json(p) if os.path.exists(p) else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['sheets', 'check', 'merge'])
    ap.add_argument('lib')
    ap.add_argument('--only')
    a = ap.parse_args()
    if a.cmd == 'sheets': sheets(a.lib, set(a.only.split(',')) if a.only else None)
    elif a.cmd == 'check': check(a.lib)
    else: merge(a.lib)


if __name__ == '__main__':
    main()

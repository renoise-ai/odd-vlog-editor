"""第 2 步：按模板给每个镜头位自动派素材，生成剪辑计划初稿 edit_plan.json，再由 Agent 看图修改。

用法：python3 plan.py <工作目录> <模板 id> [--name 署名] [--city 城市] [--card 第一行/第二行/落款] [--caption 一句吐槽]

派片规则（代码算，不靠感觉）：
- 素材的高分片段按分数排队，依次填进镜头位；相邻两个位不用同一段素材；
- 快闪位、便签位优先用画面稳（机身不晃、动作小）的片段；
- 跳切推近位（zoom）三个位用同一段素材的同一刻，逐级放大 1.0 / 1.3 / 1.7；
- 素材片段不够时，同一段素材里再往后取（in 点后移），最后才重复用。
叠加元素：把模板在该位的提示（cue）带进来，锚点先放默认位置并标 needs_anchor，由 Agent 看预览图后改。
"""
import argparse, os
from common import load_json, save_json, load_template


def window_cands(foot):
    """素材的高分片段，按分数从高到低排（编排器也用它当画面分）。"""
    cands = []
    for c in foot['clips']:
        for w in c['windows']:
            cands.append(dict(clip=c['id'], t0=w['t0'], score=w['score'], calm=w.get('shake', 0) + w.get('action', 0) * 0.3,
                              dur=c['duration']))
    cands.sort(key=lambda x: -x['score'])
    return cands


def assign_slots(tpl, foot):
    """老派片逻辑：高分片段贪心填位（规则见文件头），返回计划里的 slots 列表。"""
    clips = {c['id']: c for c in foot['clips']}
    cands = window_cands(foot)
    used = {}          # clip -> 已用到的时间点列表
    slots = []
    prev_clip = None
    zoom_src = None
    for s in tpl['slots']:
        need = s['dur']
        if s['role'] == 'zoom' and zoom_src:
            clip, tin, zi = zoom_src
            zi += 1; zoom_src = (clip, tin, zi)
            slots.append(dict(i=s['i'], clip=clip, **{'in': round(tin + 0.05 * zi, 2)}, crop=[0.5, 0.45], zoom=[1.0, 1.3, 1.7][min(zi, 2)],
                              overlays=[]))
            prev_clip = clip
            continue
        pool = cands
        if s['role'] in ('burst', 'card'):
            pool = sorted(cands, key=lambda x: (x['calm'], -x['score']))
        pick = None
        for c in pool:
            if c['clip'] == prev_clip: continue
            if any(abs(c['t0'] - u) < 0.6 for u in used.get(c['clip'], [])): continue
            if c['t0'] + need > c['dur'] + 0.05 and c['dur'] >= need: continue
            pick = c; break
        if pick is None:                         # 高分片段用完：在用过最少的素材里往后取
            cid = min(clips, key=lambda k: (len(used.get(k, [])), k == prev_clip))
            last = max(used.get(cid, [-1.0]))
            t0 = last + 0.8 if last + 0.8 + need <= clips[cid]['duration'] else 0.0
            pick = dict(clip=cid, t0=round(t0, 2))
        used.setdefault(pick['clip'], []).append(pick['t0'])
        prev_clip = pick['clip']
        slot = dict(i=s['i'], clip=pick['clip'], **{'in': pick['t0']}, crop=[0.5, 0.45], zoom=1.0, overlays=[])
        if s['role'] == 'zoom':
            zoom_src = (pick['clip'], pick['t0'], 0)
        slots.append(slot)       # 贴纸和描边不在这里加：由 decorate.py 按素材里真实识别到的主体决定
    return slots


def base_plan(a, slots):
    """计划外壳：署名、城市、便签、吐槽、开场锚点 + 镜头位。"""
    return dict(template=a.template, name=a.name, city=a.city or None,
                card=[x for x in a.card.split('/') if x] or ['我平凡', '也更爱自由', f'{a.name}.'],
                caption=a.caption or None,
                hook=dict(at=[0.5, 0.3], angle=-6, width=0.62, needs_anchor=True),
                slots=slots)


def add_args(ap):
    ap.add_argument('work'); ap.add_argument('template')
    ap.add_argument('--name', default='ODD'); ap.add_argument('--city', default='')
    ap.add_argument('--card', default=''); ap.add_argument('--caption', default='')


def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    a = ap.parse_args()
    tpl = load_template(a.template)
    foot = load_json(os.path.join(a.work, 'footage.json'))
    clips = {c['id']: c for c in foot['clips']}
    slots = assign_slots(tpl, foot)
    plan = base_plan(a, slots)
    out = os.path.join(a.work, 'edit_plan.json')
    save_json(plan, out)
    n_clip = len({s['clip'] for s in slots})
    print(f"模板 {tpl['name']}：{len(slots)} 个镜头位，用了 {n_clip}/{len(clips)} 段素材 → {out}")
    short = len(clips) < len(slots) * 0.5
    if short:
        print(f'⚠️ 素材段数（{len(clips)}）不到镜头位的一半，会有较多重复取材，建议补拍或换镜头少的模板。')


if __name__ == '__main__':
    main()

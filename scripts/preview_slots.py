"""第 3 步：把剪辑计划里每个镜头位的画面（已按 3:4 裁好）拼成带坐标格的预览图，给 Agent 定贴纸/文字/片名的位置。

用法：python3 preview_slots.py <工作目录> [--at mid|start]
产出：<工作目录>/slots_01.jpg …（每张 8 个镜头位）。每格标：镜头位编号、角色、模板提示的叠加元素、素材编号和入点。
格线是 0.1 一格的相对坐标，横 x 竖 y，左上角 (0,0)；edit_plan.json 里的 at 就填这个坐标。
已经填了 at 的叠加元素会画成红色十字，方便核对。
"""
import argparse, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from common import load_json, load_template, find_font, FPS, LABEL_FONTS, CJK_FONTS, save_sheet
from render import decode_slot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work'); ap.add_argument('--at', default='start')
    a = ap.parse_args()
    plan = load_json(os.path.join(a.work, 'edit_plan.json'))
    tpl = load_template(plan['template'])
    foot = {c['id']: c for c in load_json(os.path.join(a.work, 'footage.json'))['clips']}
    ps = {s['i']: s for s in plan['slots']}
    fnt = ImageFont.truetype(find_font(*LABEL_FONTS), 15)
    fcn = ImageFont.truetype(find_font(*CJK_FONTS), 15)
    w, h = 300, 400
    tiles = []
    for s in tpl['slots']:
        p = ps[s['i']]
        off = 0 if a.at == 'start' else s['dur'] / 2
        if p.get('overlays'): off = p['overlays'][0].get('t', 0.08)
        im = Image.fromarray(decode_slot(foot[p['clip']], p['in'] + off, 1, p.get('crop', [0.5, 0.45]), p.get('zoom', 1.0),
                                         tpl['look'], w, h)[0])
        d = ImageDraw.Draw(im, 'RGBA')
        for k in range(1, 10):
            d.line([(w * k / 10, 0), (w * k / 10, h)], fill=(255, 255, 255, 70 if k != 5 else 140))
            d.line([(0, h * k / 10), (w, h * k / 10)], fill=(255, 255, 255, 70 if k != 5 else 140))
            d.text((w * k / 10 + 2, 2), f'.{k}', fill=(255, 255, 0, 220), font=fnt)
            d.text((2, h * k / 10 + 1), f'.{k}', fill=(0, 255, 255, 220), font=fnt)
        marks = [o['at'] for o in p.get('overlays', [])]
        if s['role'] == 'hook' and plan.get('hook'): marks.append(plan['hook'].get('at'))
        if p.get('text_at'): marks.append(p['text_at'])
        for m in marks:
            if not m: continue
            x, y = m[0] * w, m[1] * h
            d.line([(x - 10, y), (x + 10, y)], fill=(255, 40, 40, 255), width=3)
            d.line([(x, y - 10), (x, y + 10)], fill=(255, 40, 40, 255), width=3)
        cue = s.get('cue') or ''
        ovs = ','.join(o['kind'] for o in p.get('overlays', []))
        lab = f"#{s['i']} {s['role']} {s['dur']:.2f}s  {p['clip']}@{p['in']}"
        lab2 = (f'提示:{cue} ' if cue else '') + (f'已放:{ovs}' if ovs else '')
        d.rectangle([0, h - 44, w, h], fill=(0, 0, 0, 190))
        d.text((4, h - 42), lab, fill=(255, 220, 0, 255), font=fnt)
        d.text((4, h - 22), lab2[:30], fill=(255, 255, 255, 255), font=fcn)
        tiles.append(im)
    outs = []
    for pg in range(0, len(tiles), 8):
        chunk = tiles[pg:pg + 8]
        sheet = Image.new('RGB', (4 * (w + 4) + 4, 2 * (h + 4) + 4), 'white')
        for j, im in enumerate(chunk):
            sheet.paste(im, (4 + (j % 4) * (w + 4), 4 + (j // 4) * (h + 4)))
        path = save_sheet(sheet, os.path.join(a.work, f'slots_{pg // 8 + 1:02d}.jpg')); outs.append(path)
    print('\n'.join(outs))


if __name__ == '__main__':
    main()

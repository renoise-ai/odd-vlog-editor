"""检查成片：抽帧拼图（标真实秒数和镜头位编号），给 Agent 看画面；同时核对时长、音画长度、剪辑点是否落在模板时间轴上。

用法：python3 qa.py <成片.mp4> <模板 id> [--fps 5] [--out 拼图前缀]
产出：<前缀>_01.jpg …（每张 5×4 = 20 帧）
"""
import argparse, os, subprocess, json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from common import load_template, find_font, probe, LABEL_FONTS, save_sheet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video'); ap.add_argument('template'); ap.add_argument('--fps', type=float, default=5)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    tpl = load_template(a.template)
    out = a.out or os.path.splitext(a.video)[0] + '_qa'
    fnt = ImageFont.truetype(find_font(*LABEL_FONTS), 18)
    cap = cv2.VideoCapture(a.video)
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(vfps / a.fps)))
    tiles = []
    bounds = [s['t0'] for s in tpl['slots']]
    for i in range(0, nfr, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok: break
        t = i / vfps
        si = max(k for k, b in enumerate(bounds) if b <= t + 1e-6)
        im = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        im = im.resize((216, round(216 * im.height / im.width)))
        d = ImageDraw.Draw(im)
        lab = f'{t:.1f}s #{si}'
        d.rectangle([0, 0, d.textlength(lab, font=fnt) + 8, 22], fill=(0, 0, 0))
        d.text((4, 1), lab, fill=(255, 220, 0), font=fnt)
        tiles.append(im)
    cap.release()
    per = 20
    paths = []
    for p in range(0, len(tiles), per):
        chunk = tiles[p:p + per]
        tw, th = chunk[0].size
        sheet = Image.new('RGB', (5 * (tw + 3) + 3, 4 * (th + 3) + 3), 'white')
        for j, im in enumerate(chunk):
            sheet.paste(im, (3 + (j % 5) * (tw + 3), 3 + (j // 5) * (th + 3)))
        path = save_sheet(sheet, f'{out}_{p // per + 1:02d}.jpg'); paths.append(path)
    info = probe(a.video)
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a:0', '-show_entries', 'stream=duration', '-of', 'csv=p=0', a.video],
                       capture_output=True, text=True).stdout.strip()
    print(json.dumps(dict(video=a.video, size=f"{info['width']}x{info['height']}", duration=round(info['duration'], 3),
                          template_duration=tpl['duration'], audio_duration=float(r) if r else None, sheets=paths),
                     ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()

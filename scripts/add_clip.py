"""把一段新视频（通常是 Renoise 生成的超现实开场镜头）登记进 footage.json，之后就能在剪辑计划里像普通素材一样用。

用法：python3 add_clip.py <工作目录> <视频路径> [--id AI01]
"""
import argparse, os
from common import load_json, save_json, probe
from ingest import make_proxy, frame_stats, windows, contact_sheet, jumps
from common import find_font, LABEL_FONTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work'); ap.add_argument('video'); ap.add_argument('--id', default=None)
    a = ap.parse_args()
    fp = os.path.join(a.work, 'footage.json')
    foot = load_json(fp)
    cid = a.id or f"AI{sum(1 for c in foot['clips'] if c['id'].startswith('AI')) + 1:02d}"
    if any(c['id'] == cid for c in foot['clips']): raise SystemExit(f'{cid} 已存在')
    info = probe(a.video)
    proxy = os.path.join(a.work, 'proxy', f'{cid}.mp4'); make_proxy(a.video, proxy, info)
    st = frame_stats(proxy)
    sheet = os.path.join(a.work, 'sheets', f'{cid}.jpg')
    contact_sheet(proxy, sheet, cid, info['duration'], find_font(*LABEL_FONTS))
    foot['clips'].append(dict(id=cid, file=os.path.basename(a.video), path=os.path.abspath(a.video), proxy=os.path.abspath(proxy),
                              sheet=os.path.abspath(sheet), orient='portrait' if info['height'] > info['width'] else 'landscape',
                              **info, shake=0, windows=windows(st, info['duration']), generated=True))
    import sharpness
    foot['clips'][-1]['blur'] = sharpness.measure(foot['clips'][-1])
    foot['clips'][-1]['jumps'] = jumps(proxy)
    save_json(foot, fp)
    print(f'已登记 {cid}：{a.video}（{info["duration"]:.1f}s）拼图 {sheet}')


if __name__ == '__main__':
    main()

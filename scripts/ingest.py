"""第 1 步：扫描素材文件夹，给每段素材打分、找出最值得用的片段，并出拼图给 Agent 看内容。

用法：python3 ingest.py <素材文件夹> <工作目录>
产出：<工作目录>/footage.json、<工作目录>/sheets/<素材编号>.jpg、<工作目录>/proxy/<素材编号>.mp4

打分全是代码算的（清晰度、主体动作、机身晃动、曝光），画面里拍的是什么由 Agent 看拼图判断。
另外每 0.5 秒量一次原片的绝对清晰度和亮度（sharpness.py，存在每段素材的 blur 里），编排和渲染靠它保证成片不糊不黑；
素材内部的剪辑点、甩镜、变焦跳切记在 jumps 里，编排时镜头位不跨过它们。
"""
import os, sys, subprocess
import cv2
import numpy as np
from common import VIDEO_EXT, probe, sdr_chain, save_json, load_json, find_font, LABEL_FONTS, save_sheet
import sharpness

PROXY_H = 480          # 代理视频高度（竖拍）/ 宽度（横拍）取短边 360
PFPS = 10


def make_proxy(src, dst, info):
    short = 360
    sc = f'scale={short}:-2' if info['width'] <= info['height'] else f'scale=-2:{short}'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', src, '-vf', f"{sdr_chain(info['hdr'])},{sc},fps={PFPS}",
                    '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '26', dst], check=True)


def frame_stats(proxy):
    cap = cv2.VideoCapture(proxy)
    prev = None; rows = []
    while True:
        ok, f = cap.read()
        if not ok: break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2))
        sharp = cv2.Laplacian(small, cv2.CV_64F).var()
        bright = float(g.mean())
        if prev is None:
            cam = local = 0.0
        else:
            # 整体位移 = 机身晃动/运镜；去掉整体位移后的残差 = 画面里的主体动作
            (dx, dy), _ = cv2.phaseCorrelate(np.float32(prev), np.float32(small))
            cam = float(np.hypot(dx, dy))
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            shifted = cv2.warpAffine(prev, M, (small.shape[1], small.shape[0]), borderMode=cv2.BORDER_REPLICATE)
            local = float(np.abs(small.astype(np.float32) - shifted.astype(np.float32))[8:-8, 8:-8].mean())
        rows.append((sharp, bright, cam, local))
        prev = small
    cap.release()
    return np.array(rows) if rows else np.zeros((0, 4))


JUMP_CORR, JUMP_DIFF = 0.6, 30.0


def jumps(proxy):
    """素材内部画面突变的时刻（秒）：快剪合集里的剪辑点（前后两帧颜色分布相关 < 0.6），甩镜、变焦跳切这类一帧之内的突变
    （缩略灰度平均差 > 30，且是前后几帧差值中位数的 2.5 倍以上；边走边拍、手在镜头前晃这种持续的大变化不算）。
    编排时一个镜头位不跨过这些时刻，否则成片里一个镜头中途跳画面。"""
    cap = cv2.VideoCapture(proxy)
    prev = ph = None; corr, diff = [], []
    while True:
        ok, f = cap.read()
        if not ok: break
        hist = cv2.calcHist([cv2.cvtColor(f, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256]); cv2.normalize(hist, hist)
        g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (48, 64)).astype(np.float32)
        if prev is not None:
            corr.append(cv2.compareHist(ph, hist, cv2.HISTCMP_CORREL)); diff.append(float(np.abs(g - prev).mean()))
        prev, ph = g, hist
    cap.release()
    out = []
    for i, (c, d) in enumerate(zip(corr, diff)):
        around = diff[max(0, i - 3):i] + diff[i + 1:i + 4]
        if c < JUMP_CORR or (d > JUMP_DIFF and d > 2.5 * (np.median(around) if around else 0)):
            out.append(round((i + 1) / PFPS, 2))
    return out


def windows(st, dur, win=1.0, step=0.25):
    """滑动窗口打分，返回不重叠的高分片段（每段素材按时长给名额）。"""
    if len(st) < 3: return [dict(t0=0.0, t1=round(dur, 2), score=0.0)]
    n = len(st)
    sharp_ref = np.percentile(st[:, 0], 90) + 1e-6
    res = []
    w = max(1, int(win * PFPS))
    for i in range(0, max(1, n - w + 1), max(1, int(step * PFPS))):
        s = st[i:i + w]
        sharp = float(np.clip(np.median(s[:, 0]) / sharp_ref, 0, 1.2))
        bright = float(np.median(s[:, 1]))
        shake = float(np.percentile(s[:, 2], 80))
        action = float(np.median(s[:, 3]))
        expo_pen = 0.5 if bright < 25 or bright > 225 else 0.0
        # 有小动作加分，但动作太猛（乱晃）扣分；机身晃动扣分
        act_score = min(action, 12) / 12 - max(0, action - 25) / 25
        score = 0.55 * sharp + 0.45 * act_score - 0.08 * min(shake, 10) - expo_pen
        res.append(dict(t0=round(i / PFPS, 2), t1=round(min(dur, (i + w) / PFPS), 2), score=round(score, 3),
                        sharp=round(sharp, 2), action=round(action, 1), shake=round(shake, 1), bright=round(bright)))
    quota = max(1, min(6, int(dur / 2.0)))
    picked = []
    for r in sorted(res, key=lambda r: -r['score']):
        if all(r['t1'] <= p['t0'] or r['t0'] >= p['t1'] for p in picked):
            picked.append(r)
        if len(picked) >= quota: break
    return sorted(picked, key=lambda r: r['t0'])


def contact_sheet(proxy, dst, cid, dur, font):
    """每段素材一张拼图：最多 12 格，左上角写「编号 秒数」，方便 Agent 说「C03 的 2.5 秒」。
    时间标签由代码按抽帧位置写，不用 ffmpeg 的 pts（fps 滤镜会让 pts 偏移）。"""
    from PIL import Image, ImageDraw, ImageFont
    n = int(min(12, max(4, dur / 0.5)))
    ts = [dur * (i + 0.5) / n for i in range(n)]
    cap = cv2.VideoCapture(proxy)
    tiles = []
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok: continue
        im = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        im = im.resize((240, round(240 * im.height / im.width)))
        d = ImageDraw.Draw(im)
        fnt = ImageFont.truetype(font, 18)
        label = f'{cid} {t:.1f}s'
        d.rectangle([0, 0, d.textlength(label, font=fnt) + 10, 24], fill=(0, 0, 0))
        d.text((5, 2), label, fill=(255, 220, 0), font=fnt)
        tiles.append(im)
    cap.release()
    cols = 4 if len(tiles) > 6 else len(tiles)
    rows = -(-len(tiles) // cols)
    tw, th = tiles[0].size
    sheet = Image.new('RGB', (cols * (tw + 3) + 3, rows * (th + 3) + 3), 'white')
    for i, im in enumerate(tiles):
        sheet.paste(im, (3 + (i % cols) * (tw + 3), 3 + (i // cols) * (th + 3)))
    save_sheet(sheet, dst)


def main(src_dir, work):
    os.makedirs(f'{work}/proxy', exist_ok=True); os.makedirs(f'{work}/sheets', exist_ok=True)
    font = find_font(*LABEL_FONTS)
    files = sorted(f for f in os.listdir(src_dir) if f.endswith(VIDEO_EXT) and not f.startswith('.'))
    if not files: raise SystemExit(f'{src_dir} 里没有视频文件')
    # 编号要稳定：已经扫过的素材保留原编号和测量结果（剪辑计划、代理视频都按编号引用），新素材接着往后编
    prev = load_json(f'{work}/footage.json') if os.path.exists(f'{work}/footage.json') else {'clips': []}
    known = {c['file']: c for c in prev['clips'] if c['id'].startswith('C') and os.path.exists(c.get('proxy', ''))}
    extra = [c for c in prev['clips'] if not c['id'].startswith('C')]          # AI 生成后登记进来的素材
    nxt = max([int(c['id'][1:]) for c in prev['clips'] if c['id'][1:].isdigit()] + [0]) + 1
    clips = []
    for f in files:
        if f in known:
            clips.append(known[f]); continue
        cid = f'C{nxt:02d}'; nxt += 1
        src = os.path.join(src_dir, f)
        info = probe(src)
        proxy = f'{work}/proxy/{cid}.mp4'
        if not os.path.exists(proxy): make_proxy(src, proxy, info)
        st = frame_stats(proxy)
        sheet = f'{work}/sheets/{cid}.jpg'
        contact_sheet(proxy, sheet, cid, info['duration'], font)
        orient = 'portrait' if info['height'] > info['width'] else 'landscape'
        clips.append(dict(id=cid, file=f, path=os.path.abspath(src), proxy=os.path.abspath(proxy),
                          sheet=os.path.abspath(sheet), orient=orient, **info,
                          shake=round(float(np.median(st[:, 2])) if len(st) else 0, 1),
                          windows=windows(st, info['duration'])))
        print(cid, f, f"{info['duration']:.1f}s", orient, 'HDR' if info['hdr'] else 'SDR',
              'best', [(w['t0'], w['score']) for w in clips[-1]['windows']])
    clips = sorted(clips, key=lambda c: int(c['id'][1:])) + extra
    for c in clips:
        if 'jumps' not in c: c['jumps'] = jumps(c['proxy'])
    todo = [c for c in clips if 'blur' not in c]           # 绝对清晰度要读原片全分辨率，并行量；量过的不重量
    if todo:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(6) as ex:
            for c, b in zip(todo, ex.map(sharpness.measure, todo)): c['blur'] = b
        print(f'量了 {len(todo)} 段素材的清晰度')
    save_json(dict(source_dir=os.path.abspath(src_dir), clips=clips), f'{work}/footage.json')
    total = sum(c['duration'] for c in clips if c['id'].startswith('C'))
    print(f'\n{len(clips)} 段素材，共 {total:.0f} 秒 → {work}/footage.json')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

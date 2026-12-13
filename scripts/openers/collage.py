"""A13 城市碎片：拼贴海报开场（ODD 原片 0-1.93 秒，01.md 第 2 节逐帧拆解）。

第一镜拆成三层逐层进场，最后落定成一张平涂海报：
  f0-f1    纯黑起片；
  f2-f5    下层（画面 55% 以下的地面、高架、楼脚）从右下沿斜线滑进来，上沿带约 6px 白边；
  f5-f11   中层（天空以外的云和楼）按撕纸轮廓从左往右展开，外轮廓 6-8px 白边，像剪下来的纸片；
  f13-f24  天空层从右上角展开，边缘是波浪形手撕白边；
  f25      白边全部消失，蓝天整块换成平涂藏蓝 (17,37,96)，云留着；
  f29-f35  直径约 0.66 画宽的圆形太阳从云后升起（竖向渐变：顶部 (235,49,23) 到底部 (237,188,105)），6 帧 ease-out 上升约 0.25 画高后停住；
  f38 起   片名两行逐行升出，夹在太阳和云之间（只在天空区域里看得见，被云和楼挡住）；
  f42 起   约 25 只黑色飞鸟剪影成群从太阳前飞过，每只 15-40px，2-3 帧一次扇翅。
天空只认蓝色（云是白的，留在中层挡太阳和片名）；认不出天空（天空不到画面 8%）就不做拼贴，只按原片时间出片名。
"""
import math
import cv2
import numpy as np
from PIL import Image, ImageDraw
from common import FPS
import overlays as ov
from .base import Track, ease_out

NAVY = (17, 37, 96)
SUN_TOP, SUN_BOT = (235, 49, 23), (237, 188, 105)
F_BOTTOM, F_MID, F_SKY, F_FLAT, F_SUN, F_TITLE, F_BIRDS = (2, 5), (5, 11), (13, 24), 25, (29, 35), 38, 42


def _sky_mask(img):
    """蓝天：先把成片的纹理（山、树、楼、缆车厢）和成片的非蓝区域标成实体，细线（电线、钢缆、铁塔的细杆）用开运算去掉，
    不让它们把天空切断；剩下的空地按连通块算，碰到画面顶边的块是天空，没碰到顶边的块（被铁塔横梁、树冠围住的那片天）
    颜色和天空一致、又不在天空最低处以下（排除地平线以下的湖面、蓝墙）也算。最后只留偏蓝的像素，云是白的、细杆不偏蓝，
    都留在中层。
    蓝的门限按压暗曝光的素材放宽：饱和度 14、亮度 40 以上、色相在青到蓝紫之间就算偏蓝。"""
    sm = cv2.resize(img, (270, 360), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(cv2.medianBlur(sm, 5), cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    blue = (H >= 88) & (H <= 132) & (S > 14) & (V > 40)
    g = cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY).astype(np.float32)
    tex = cv2.GaussianBlur(np.abs(cv2.Laplacian(g, cv2.CV_32F)), (0, 0), 2) > 5.0
    solid = (cv2.morphologyEx(tex.astype(np.uint8), cv2.MORPH_OPEN, np.ones((13, 13), np.uint8)) > 0) | \
            (cv2.morphologyEx((~blue).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)) > 0)
    n, lab, st, cen = cv2.connectedComponentsWithStats((~solid).astype(np.uint8), connectivity=8)
    top = set(np.unique(lab[:3])) - {0}
    keep = np.isin(lab, list(top)) & blue
    if keep.sum() < 50:
        return np.zeros(img.shape[:2], np.float32)
    lab_c = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref = lab_c[keep].mean(axis=0)
    floor = np.where(keep.any(axis=1))[0].max()                     # 顶边连通的天空最低到哪一行
    for i in range(1, n):
        if i in top or st[i, cv2.CC_STAT_AREA] < 40 or cen[i][1] > floor: continue
        part = (lab == i) & blue
        if part.sum() < 20: continue
        if np.linalg.norm(lab_c[part].mean(axis=0) - ref) < 18: keep |= part
    # 纹理模糊会在楼、铁塔、山脊周围留一圈没认上的蓝天：顺着和同一行天空颜色相近的蓝像素往外长回去（最多 8 格）；
    # 天空上暗下亮，按行比颜色，背光的钢梁、雪山颜色差得远，长不过去
    cnt = keep.sum(axis=1)
    rows_ok = np.where(cnt > 0)[0]
    row_ref = np.stack([np.interp(np.arange(keep.shape[0]), rows_ok, (lab_c[..., c] * keep).sum(axis=1)[rows_ok] / cnt[rows_ok])
                        for c in range(3)], axis=1)
    near = (blue & (np.linalg.norm(lab_c - row_ref[:, None, :], axis=2) < 14)).astype(np.uint8)
    keep = keep.astype(np.uint8)
    for _ in range(8):
        keep = cv2.dilate(keep, np.ones((3, 3), np.uint8)) & near | keep
    m = cv2.morphologyEx(keep.astype(np.float32), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return cv2.GaussianBlur(cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR), (0, 0), 1.5)


def _torn(mask, width, seed):
    """撕纸白边：mask 外扩 width 像素再加随机起伏，返回白边那一圈（0-1）。"""
    rng = np.random.default_rng(seed)
    h, w = mask.shape
    noise = cv2.resize(rng.random((max(2, h // 18), max(2, w // 18))).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    dist = cv2.distanceTransform((mask < 0.5).astype(np.uint8), cv2.DIST_L2, 3)
    ring = ((dist > 0) & (dist < width * (0.6 + 0.8 * noise))).astype(np.float32)
    return cv2.GaussianBlur(ring, (0, 0), 0.7)


def _bird(size, phase):
    """一只飞鸟剪影：M 形两翼，phase 0/1/2 是扇翅的三个姿态。"""
    s = int(size) * 2
    im = Image.new('L', (s, s), 0); d = ImageDraw.Draw(im)
    lift = (-0.35, 0.0, 0.3)[phase % 3] * s
    c = s / 2
    pts = [(0.05 * s, c + lift * 0.6), (0.3 * s, c + lift), (c, c + 0.12 * s), (0.7 * s, c + lift), (0.95 * s, c + lift * 0.6)]
    d.line(pts, fill=255, width=max(2, s // 9), joint='curve')
    return np.asarray(im.resize((int(size), int(size)), Image.LANCZOS)).astype(np.float32) / 255


def _place(sky, tmpl, prefer, thr, pad=0, q=4):
    """在天空蒙版里给贴图找位置：贴图不透明的部分落在天空里的比例（露出比例）不低于 thr 的位置中，挑离 prefer（左上角像素坐标）最近的；
    都不够就挑露出比例最高的。贴图离画面左右边至少 pad 像素。返回 (x, y, 露出比例)，坐标是贴图左上角。q 是先缩小几倍再算，省时间。"""
    sm = cv2.resize(sky, (sky.shape[1] // q, sky.shape[0] // q), interpolation=cv2.INTER_AREA).astype(np.float32)
    tp = cv2.resize(tmpl, (max(1, tmpl.shape[1] // q), max(1, tmpl.shape[0] // q)), interpolation=cv2.INTER_AREA).astype(np.float32)
    if tp.shape[0] > sm.shape[0] or tp.shape[1] > sm.shape[1] or tp.sum() <= 0: return prefer[0], prefer[1], 0.0
    frac = cv2.matchTemplate(sm, tp, cv2.TM_CCORR) / tp.sum()
    ys, xs = np.mgrid[0:frac.shape[0], 0:frac.shape[1]]
    if pad: frac[(xs < pad / q) | (xs > frac.shape[1] - 1 - pad / q)] = -1
    ok = frac >= thr
    if ok.any():
        d = np.hypot(xs - prefer[0] / q, ys - prefer[1] / q); d[~ok] = np.inf
        y, x = np.unravel_index(np.argmin(d), d.shape)
    else:
        y, x = np.unravel_index(np.argmax(frac), frac.shape)
    return int(x * q), int(y * q), float(frac[y, x])


class CollagePoster(Track):
    def __init__(self, spec, env):
        super().__init__(spec, env)
        self.name = (env['plan'].get('name') or 'MY').upper()

    def slot_ready(self, ctx, rel):
        if rel != 0: return
        w, h, S = self.w, self.h, self.S
        k_end = min(ctx.n, int(round((self.t1 - ctx.s['t0']) * FPS)))
        skies = [_sky_mask(ctx.frames[k]) for k in range(k_end)]
        sky0 = skies[min(len(skies) - 1, F_FLAT)] if skies else np.zeros((h, w), np.float32)
        do_collage = sky0.mean() >= 0.08
        yy = np.arange(h, dtype=np.float32)[:, None]
        rng = np.random.default_rng(5)
        # 太阳和片名的位置：原片太阳在画面正中、片名在左上；前景（铁塔、楼、树）挡住天空时，挪到运镜全程平均露在天空里的位置，
        # 原位附近优先；太阳放不下就缩小（0.66 → 0.46 画宽），片名放不下就缩字。
        tmpl = lambda rh: np.asarray(ov.title_stack([self.name, 'MOMENT'], 9.0, width_px=w, margin=0, row_h=rh))[..., 3].astype(np.float32) / 255
        def crop_w(a):
            cols = np.where(a.max(axis=0) > 0)[0]
            return a[:, :cols.max() + 1] if len(cols) else a
        sun_y0, sun_y1 = int(0.62 * h), int(0.37 * h)                  # 太阳从这里升到这里（圆心）
        D, sun_x, sun_rise = int(0.66 * w), int(0.5 * w), int(0.25 * h)
        title_xy, title_rh, title_front = (int(60 * S), int(0.12 * h)), int(200 * S), False
        if do_collage:
            sky_sun = np.mean(skies[min(F_SUN[1], len(skies) - 1):], axis=0)
            for d in (0.66, 0.56, 0.46):
                Dd = int(d * w); c = np.zeros((Dd, Dd), np.float32); cv2.circle(c, (Dd // 2, Dd // 2), Dd // 2 - 1, 1.0, -1)
                x, y, fr = _place(sky_sun, c, (sun_x - Dd // 2, sun_y1 - Dd // 2), 0.85)
                if fr >= 0.85 or d == 0.46:
                    D, sun_x, sun_y1 = Dd, x + Dd // 2, y + Dd // 2; sun_y0 = sun_y1 + sun_rise
                    break
            # 片名：运镜全程平均下来几乎全在天空里（≥ 95%）才夹进天空；否则压在前景上面，挑大半落在天空里、少挡主体的位置
            sky_title = np.mean(skies[min(F_TITLE, len(skies) - 1):], axis=0)
            front = None
            for r in (200, 170, 140, 115):
                rh = int(r * S); a = crop_w(tmpl(rh))
                x, y, fr = _place(sky_title, a, title_xy, 0.95, pad=int(40 * S))
                if fr >= 0.95: title_xy, title_rh = (x, y), rh; break
                if front is None and fr >= 0.6: front = ((x, y), rh)
            else:
                title_front = True
                if front: title_xy, title_rh = front
        print(f"开场/包装 A13 拼贴海报：{'天空占画面 %.0f%%，分层拼贴 + 平涂天空 + 太阳（直径 %.2f 画宽，圆心 %.2f,%.2f）+ 飞鸟；片名%s' % (sky0.mean() * 100, D / w, sun_x / w, sun_y1 / h, '压在前景上（天空里放不下）' if title_front else '夹在天空里（左上角 %.2f,%.2f，字高 %dpx）' % (title_xy[0] / w, title_xy[1] / h, title_rh)) if do_collage else '认不出蓝天，只出片名'}", flush=True)
        # 太阳贴图（竖向渐变圆）
        g = np.linspace(0, 1, D, dtype=np.float32)[:, None, None]
        sun = (np.float32(SUN_TOP) * (1 - g) + np.float32(SUN_BOT) * g) * np.ones((D, D, 3), np.float32)
        circ = np.zeros((D, D), np.float32); cv2.circle(circ, (D // 2, D // 2), D // 2 - 1, 1.0, -1, lineType=cv2.LINE_AA)
        birds = [dict(x0=rng.uniform(-0.35, -0.05) * w, y0=rng.uniform(0.18, 0.42) * h, sz=rng.uniform(15, 40) * S,
                      ph=int(rng.integers(3)), vx=rng.uniform(0.022, 0.03) * w, vy=rng.uniform(-0.004, 0.002) * h) for _ in range(25)]
        for k in range(min(ctx.n, k_end)):
            f = ctx.frames[k].astype(np.float32)
            sky = skies[k] if do_collage else np.zeros((h, w), np.float32)
            nonsky = 1 - sky
            low = (yy > 0.55 * h).astype(np.float32) * np.ones((1, w), np.float32)
            if do_collage and k < F_FLAT:
                out = np.zeros_like(f)
                # 下层：从右下沿斜线滑进来
                u = ease_out((k - F_BOTTOM[0] + 1) / (F_BOTTOM[1] - F_BOTTOM[0] + 1))
                if k >= F_BOTTOM[0]:
                    A = np.float32([[1, 0, (1 - u) * 0.6 * w], [0, 1, (1 - u) * 0.45 * h]])
                    mb = cv2.warpAffine(low * nonsky, A, (w, h)); fb = cv2.warpAffine(f, A, (w, h))
                    edge = _torn(mb, 6 * S, 1) * (k < F_FLAT)
                    out = out * (1 - mb[..., None]) + fb * mb[..., None]
                    out = out * (1 - edge[..., None]) + 245 * edge[..., None]
                # 中层：天空以外的上半部分，撕纸轮廓从左往右展开
                if k >= F_MID[0]:
                    u = ease_out((k - F_MID[0] + 1) / (F_MID[1] - F_MID[0] + 1))
                    wob = np.sin(yy / h * 9 + 1.3) * 0.04 * w
                    reveal = (np.arange(w)[None, :] < u * 1.1 * w + wob).astype(np.float32)
                    mm = (1 - low) * nonsky * reveal
                    edge = _torn(mm, 7 * S, 2)
                    out = out * (1 - mm[..., None]) + f * mm[..., None]
                    out = out * (1 - edge[..., None]) + 245 * edge[..., None]
                # 天空层：从右上角展开，波浪手撕边
                if k >= F_SKY[0]:
                    u = ease_out((k - F_SKY[0] + 1) / (F_SKY[1] - F_SKY[0] + 1))
                    xx = np.arange(w, dtype=np.float32)[None, :]
                    r = np.hypot(w - xx, yy) + np.sin(np.arctan2(yy, w - xx) * 14) * 0.02 * w
                    ms = sky * (r < u * 1.5 * h).astype(np.float32)
                    edge = _torn(ms, 8 * S, 3)
                    out = out * (1 - ms[..., None]) + f * ms[..., None]
                    out = out * (1 - edge[..., None]) + 245 * edge[..., None]
                f = out
            elif do_collage:
                # 平涂藏蓝天空 + 太阳（只在天空里，被云和楼挡住）
                f = f * (1 - sky[..., None]) + np.float32(NAVY) * sky[..., None]
                if k >= F_SUN[0]:
                    u = ease_out((k - F_SUN[0] + 1) / (F_SUN[1] - F_SUN[0] + 1))
                    sy = int(sun_y0 - sun_rise * u); sx = sun_x
                    lay = np.zeros((h, w, 3), np.float32); al = np.zeros((h, w), np.float32)
                    y0, x0 = sy - D // 2, sx - D // 2
                    ya, yb, xa, xb = max(0, y0), min(h, y0 + D), max(0, x0), min(w, x0 + D)
                    if ya < yb and xa < xb:
                        lay[ya:yb, xa:xb] = sun[ya - y0:yb - y0, xa - x0:xb - x0]; al[ya:yb, xa:xb] = circ[ya - y0:yb - y0, xa - x0:xb - x0]
                    al = al * sky
                    f = f * (1 - al[..., None]) + lay * al[..., None]
                if k >= F_BIRDS:
                    j = k - F_BIRDS
                    for b in birds:
                        sp = _bird(b['sz'], b['ph'] + j // 2)
                        x, y = int(b['x0'] + b['vx'] * j), int(b['y0'] + b['vy'] * j)
                        hh_, ww_ = sp.shape
                        ya, yb, xa, xb = max(0, y), min(h, y + hh_), max(0, x), min(w, x + ww_)
                        if ya < yb and xa < xb:
                            a_ = sp[ya - y:yb - y, xa - x:xb - x][..., None]
                            f[ya:yb, xa:xb] = f[ya:yb, xa:xb] * (1 - a_) + 12 * a_
            elif k < 2:
                f = f * 0
            if k < 2: f = f * 0                                          # 纯黑起片
            # 片名：夹在太阳和云之间（有天空时只在天空里看得见）
            if k >= F_TITLE:
                tl = ov.title_stack([self.name, 'MOMENT'], (k - F_TITLE) / FPS, width_px=w, margin=title_xy[0], row_h=title_rh)
                ta = np.zeros((h, w), np.float32); tc = np.zeros((h, w, 3), np.float32)
                y0 = title_xy[1]; arr = np.asarray(tl).astype(np.float32)
                hh_ = min(arr.shape[0], h - y0)
                ta[y0:y0 + hh_] = arr[:hh_, :w, 3] / 255; tc[y0:y0 + hh_] = arr[:hh_, :w, :3]
                if do_collage and not title_front: ta = ta * sky
                f = f * (1 - ta[..., None]) + tc * ta[..., None]
            ctx.frames[k] = f.clip(0, 255).astype(np.uint8)


REGISTRY = {'A13': CollagePoster}
NAMES = {'A13': '拼贴海报开场'}

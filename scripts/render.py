"""第 4 步：按剪辑计划渲染成片（卡点 + 转场 + 调曝光 + 画幅 + 开场钩子 + 涂鸦跟随 + 前景遮挡 + 平面贴字 + 水印 + 模板音乐）。

图层顺序：底片（加运镜，转场跨镜头改画面）→ 前景后面的字和贴纸（z=behind）→ 前景物体原像素放回（蒙版来自识别抠轮廓）
→ 最上层贴纸文字 → 水印边框 → 画幅（3:4 满屏，或 9:16 黑底里放 3:4 卡片）。

用法：python3 render.py <工作目录> [--preview]
  --preview  540×720 快速预览（检查用，不出最终画质）
产出：<工作目录>/out/<模板>_<时间>.mp4
"""
import argparse, math, os, subprocess, time
import cv2
import numpy as np
from PIL import Image, ImageDraw
from common import W, H, FPS, TEMPLATES, load_json, load_template, probe, sdr_chain, template_music
import sharpness
import overlays as ov
import layers
import transitions as tr
import effects as fx
import openers as op

# 调色只做一件事：整条片子统一调低曝光，其他参数（白平衡、饱和度、对比度、高光、锐化、色偏）都不动。
# 也不加把白色拉亮的高光曲线：反差会变硬、大片蓝天蓝海发浓，压暗后的朦胧感就没了。
# 降多少由代码算：让整片中间调亮度和模板原片一致（look.target.p50），只往暗调、不往亮调；
# 计划里写 "exposure_ev": -1.0 这类数值可手动指定。
DEFAULT_P50 = 62.0          # 参考原片中间调亮度的中位水平，模板没写时用
EV_RANGE = (-1.7, 0.0)      # ODD 教程拍摄时压 1.3~1.7 档，后期最多也压这么多


def fr(t): return int(round(t * FPS))


def srgb2lin(x):
    x = np.asarray(x, float)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin2srgb(x):
    x = np.clip(np.asarray(x, float), 0, None)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def shot_p50(clip, t_in, dur):
    """用代理视频（已转 SDR）量这一段画面亮度的中位数（0-255）。"""
    cap = cv2.VideoCapture(clip['proxy'])
    P = []
    for k in range(5):
        cap.set(cv2.CAP_PROP_POS_MSEC, (t_in + dur * (k + 0.5) / 5) * 1000)
        ok, f = cap.read()
        if ok: P.append(np.median(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)))
    cap.release()
    return float(np.median(P)) if P else None


def film_ev(plan, tpl, foot):
    """整条片子统一的曝光调整（档）：各镜头中间调换成线性光取中位，算出降到原片水平要压几档。"""
    if plan.get('exposure_ev') is not None: return float(plan['exposure_ev'])
    ps = {s['i']: s for s in plan['slots']}
    lins = []
    for s in tpl['slots']:
        p = ps[s['i']]
        v = shot_p50(foot[p['clip']], p['in'], s['dur'])
        if v is not None: lins.append(float(srgb2lin(v / 255)))
    if not lins: return 0.0
    tgt = (tpl['look'].get('target') or {}).get('p50', DEFAULT_P50)
    return round(float(np.clip(np.log2(srgb2lin(tgt / 255) / max(np.median(lins), 1e-4)), *EV_RANGE)), 2)


def exposure_filter(ev):
    """线性光里整体乘 2^ev，和相机少进光一样：亮度按比例变暗，颜色之间的关系不变。"""
    if abs(ev) < 0.01: return ''
    xs = np.linspace(0, 1, 33)
    ys = lin2srgb(srgb2lin(xs) * 2 ** ev)
    return "curves=all='" + ' '.join(f'{a:.4f}/{b:.4f}' for a, b in zip(xs, ys)) + "'"


def crop_box(clip, crop, zoom):
    sw, sh = clip['width'], clip['height']
    cw = min(sw, sh * 3 / 4) / max(zoom, 1.0)
    ch = cw * 4 / 3
    cx = min(max(crop[0] * sw, cw / 2), sw - cw / 2)
    cy = min(max(crop[1] * sh, ch / 2), sh - ch / 2)
    return int(cw) // 2 * 2, int(ch) // 2 * 2, int(cx - cw / 2), int(cy - ch / 2)


def slot_vf(clip, t_in, dur, crop, zoom, look, w, h, push=0.0):
    """一个镜头位的滤镜链：HDR 转 SDR → 30fps → 裁 3:4 → 缩放 →（可选）缓推 → 调低曝光。
    look 里的 ev 是整片统一的曝光调整（render 开头用 film_ev 算好放进去）；push 是整段镜头缓慢推近的幅度。"""
    cw, ch, x, y = crop_box(clip, crop, zoom)
    vf = f"{sdr_chain(clip['hdr'])},fps={FPS},crop={cw}:{ch}:{x}:{y},scale={w}:{h}:flags=lanczos"
    if push > 0 and dur > 0:
        vf += (f",scale=w='trunc({w}*(1+{push}*min(t/{dur:.3f}\\,1))/2)*2':h='trunc({h}*(1+{push}*min(t/{dur:.3f}\\,1))/2)*2'"
               f":eval=frame:flags=bicubic,crop={w}:{h}")
    ef = exposure_filter(look.get('ev', 0.0))
    return vf + (',' + ef if ef else '')


MOTION_CAP = dict(scale=(0.85, 1.5), rot=12.0, shift=0.12)
FOCUS_FILL = 0.92        # 主体框放大后最多占画面宽 / 高的比例，再大主体就顶出画面了
FOCUS_KEEP = 0.9         # 运镜每一帧主体框至少还有这么多留在画面里（和不加运镜时比）


def _dejitter(m, whip):
    """去掉运镜曲线里的手持抖动：原片是手机拍的，估出来的曲线带着细碎来回晃，叠在用户本来就手持晃动的素材上会抖个不停。
    7 帧中值滤波削掉来回晃、保住台阶形的卡点猛推，再 5 帧平滑；甩镜帧原样保留。"""
    if len(m) < 7: return m
    pad = np.pad(m, ((3, 3), (0, 0)), mode='edge')
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 7, axis=0), axis=-1)
    pad = np.pad(med, ((2, 2), (0, 0)), mode='edge')
    out = (pad[:-4] + 2 * pad[1:-3] + 3 * pad[2:-2] + 2 * pad[3:-1] + pad[4:]) / 9
    out[whip] = m[whip]
    return out


def motion_matrices(motion, n, w, h, strength=1.0, focus=None, max_mag=None):
    """把模板里的运镜曲线（每帧 [缩放, 旋转°, 横移, 竖移]，相对本镜头第一帧）变成每帧的仿射矩阵。
    - 幅度超过合理范围的（原片里人拿着手机转、主体运动带偏的估计）按比例压回范围内，保留节奏形状；
    - 去掉曲线里的手持抖动（_dejitter），只留推拉、卡点猛推、旋转、甩镜这些有意的运镜；
    - 先整体放大一点（base），保证缩小、旋转、平移时画面边缘不露黑边；
    - focus = 这个镜头位主体的框（本镜画面 0-1 坐标，编排器写进计划）：以主体为中心放大，并把运镜幅度压到
      主体放大后不超过画面的 FOCUS_FILL、每一帧主体至少 FOCUS_KEEP 留在画面里；主体占满画面的镜头基本不加运镜；
    - max_mag = 这段素材还能放大几倍而不糊（sharpness.max_zoom 扣掉裁切放大和缓推后剩下的）：运镜最大放大不超过它，超了按比例压幅度；
    - 行尾可带第 5 列 1 = 甩镜帧（原片实拍的急甩，如旷野 0.63-0.80 秒横移 0.66 画宽）：这些帧的平移不压幅度、不参与 base，
      以背向甩动的边为轴放大到补满露出的一侧，矩阵带上横向运动模糊长度，由 apply_motion 用边缘延伸 + 运动模糊补出画面外的部分；没有第 5 列的模板行为不变。"""
    if not motion: return None

    class _WhipMat(np.ndarray):          # 甩镜帧的矩阵多带一个 blur（横向运动模糊像素长度），apply_motion 认它
        blur = 0.0
    rows = motion[:n] + [motion[-1]] * max(0, n - len(motion))
    whip = np.array([len(r) > 4 and bool(r[4]) for r in rows])
    m = np.array([r[:4] for r in rows], dtype=np.float64)
    m[:, 0] = 1 + (m[:, 0] - 1) * strength; m[:, 1:] *= strength
    lo, hi = MOTION_CAP['scale']
    dev_s = m[:, 0] - 1
    k = min(1.0, (hi - 1) / max(dev_s.max(), 1e-6), (1 - lo) / max(-dev_s.min(), 1e-6))
    m[:, 0] = 1 + dev_s * k
    m[:, 1] *= min(1.0, MOTION_CAP['rot'] / max(np.abs(m[:, 1]).max(), 1e-6))
    calm = ~whip if whip.any() and not whip.all() else np.ones(len(m), bool)
    k = min(1.0, MOTION_CAP['shift'] / max(np.abs(m[calm, 2:]).max(), 1e-6))
    m[calm, 2:] *= k
    if whip.any(): m[whip, 3] *= k
    m = _dejitter(m, whip)
    if np.allclose(m, [1, 0, 0, 0], atol=2e-3): return None
    cx, cy = w / 2, h / 2
    fb = None
    if focus:
        fb = np.array([focus[0] * w, focus[1] * h, focus[2] * w, focus[3] * h], np.float64)
        cx = float(np.clip((fb[0] + fb[2]) / 2, 0, w)); cy = float(np.clip((fb[1] + fb[3]) / 2, 0, h))

    def build(f):
        """运镜幅度乘 f（0 = 不动，1 = 原样）后的矩阵、base、每帧主体留在画面里的比例。"""
        mm = m.copy()
        mm[calm, 0] = 1 + (m[calm, 0] - 1) * f; mm[calm, 1:] = m[calm, 1:] * f
        rad = np.radians(np.abs(mm[:, 1]))
        # 绕主体放大时，画面四边离放大中心的距离不再对称，补黑边要按离得最近的那条边算
        asym = 1 + 2 * max(abs(cx / w - 0.5), abs(cy / h - 0.5))
        need = (1 + 2 * (np.abs(mm[:, 2]) + np.abs(mm[:, 3])) * asym + np.sin(rad) * 1.4) / np.maximum(mm[:, 0] * np.cos(rad), 0.5)
        base = float(np.clip(need[calm].max(), 1.0, 1.6))
        vx = np.gradient(mm[:, 2]) if len(mm) > 1 else np.zeros(1)
        mats, keep = [], []
        for j, (s_, r, tx, ty) in enumerate(mm):
            A = cv2.getRotationMatrix2D((cx, cy), -r, s_ * base)       # OpenCV 角度逆时针为正，曲线里顺时针为正
            A[0, 2] += tx * w; A[1, 2] += ty * h
            if whip[j]:
                # 甩镜帧：以背向甩动的那条边为轴再放大约 1+|横移|，把露出来的一侧补满（画面糊着，多放大看不出来），残缝交给边缘延伸 + 运动模糊
                z = 1 + abs(tx) * 1.05; ax = 0.0 if tx < 0 else float(w)
                A = np.vstack([A, [0, 0, 1]]); A = (np.array([[z, 0, ax * (1 - z)], [0, z, cy * (1 - z)], [0, 0, 1]]) @ A)[:2]
                A = A.view(_WhipMat); A.blur = abs(vx[j]) * w * 0.4      # 运动模糊约为一帧位移的 0.4（原片 60fps 实拍，糊得不重）
            elif fb is not None:
                q = np.array([[fb[0], fb[1], 1], [fb[2], fb[1], 1], [fb[0], fb[3], 1], [fb[2], fb[3], 1]]) @ np.asarray(A).T
                x0, y0 = q.min(0); x1, y1 = q.max(0)
                ar = max(1.0, (x1 - x0) * (y1 - y0))
                keep.append(max(0, min(x1, w) - max(x0, 0)) * max(0, min(y1, h) - max(y0, 0)) / ar)
            mats.append(A)
        peak = base * float(mm[calm, 0].max())
        return mats, peak, (min(keep) if keep else 1.0)

    mag = max_mag if max_mag is not None else float('inf')
    if fb is None:
        cap, vis0 = mag, 0.0
    else:
        fw, fh = max(fb[2] - fb[0], 1.0) / w, max(fb[3] - fb[1], 1.0) / h
        cap = min(mag, max(1.0, min(FOCUS_FILL / fw, FOCUS_FILL / fh)))
        vis0 = (max(0, min(fb[2], w) - max(fb[0], 0)) * max(0, min(fb[3], h) - max(fb[1], 0))) / max(1.0, (fb[2] - fb[0]) * (fb[3] - fb[1]))
    def ok(r): return r[1] <= cap + 1e-3 and r[2] >= FOCUS_KEEP * vis0 - 1e-3
    r = build(1.0)
    if ok(r): return r[0]
    lo_, hi_ = 0.0, 1.0                      # 二分找主体还看得清的最大运镜幅度
    for _ in range(12):
        mid = (lo_ + hi_) / 2
        if ok(build(mid)): lo_ = mid
        else: hi_ = mid
    mats = build(lo_)[0]
    return None if lo_ < 0.05 and not whip.any() else mats


def sharp_caps(clip, t_in, dur, zoom, push):
    """不让成片糊：这段素材最多能放大 sharpness.max_zoom 倍，依次分给跳切放大、整段缓推、运镜推近，返回 (放大, 缓推, 留给运镜的倍数)。"""
    mz = sharpness.max_zoom(clip, t_in, t_in + dur)
    z = min(zoom, max(1.0, mz))
    p = min(push, max(0.0, mz / z - 1))
    return z, p, max(1.0, mz / z / (1 + p))


def apply_motion(frames, mats):
    if mats is None: return frames
    h, w = frames[0].shape[:2]
    out = []
    for f, A in zip(frames, mats):
        L = int(getattr(A, 'blur', 0))
        if L < 2:
            out.append(cv2.warpAffine(f, np.asarray(A), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101))
            continue
        # 甩镜帧：整帧横向运动模糊；出画部分用边缘像素延伸，再竖向糊开（单纯延伸会拉出一行一行的横条，镜像会露出倒影竖条或暗块）
        A_ = np.asarray(A)
        g = cv2.blur(cv2.warpAffine(f, A_, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), (L, 1), borderType=cv2.BORDER_REPLICATE)
        cov = cv2.warpAffine(np.ones((h, w), np.float32), A_, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if cov.min() > 0.99:
            out.append(g); continue
        fill = cv2.GaussianBlur(g, (0, 0), sigmaX=L * 0.3, sigmaY=max(6.0, h * 0.035))
        cov = cv2.GaussianBlur(cv2.erode(cov, np.ones((1, max(3, L // 2)), np.uint8)), (0, 0), sigmaX=max(4.0, L * 0.6), sigmaY=2)[..., None]
        out.append((g * cov + fill * (1 - cov)).astype(np.uint8))
    return out


def crt_off(img, i, subj):
    """老电视关机收尾（甜啦啦最后 4 帧，拆片笔记第 8 节）：第 0 帧桶形畸变 + 染蓝灰 + 8 条水平亮带；第 1 帧再横向收到 80%；
    第 2 帧只剩主体、其余全黑；第 3 帧主体亮度减半，中心一颗白闪点。subj 是最后一镜主体蒙版（0-1），没有就只剩闪点。"""
    h, w = img.shape[:2]
    f = img.astype(np.float32)
    if i <= 1:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx, ny = (xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)
        k = 1 + 0.08 * (nx * nx + ny * ny)                               # 桶形：中间鼓、四角往里收出黑角
        sq = 1 / 0.8 if i == 1 else 1.0                                  # 第 1 帧横向收窄到 80%
        mx, my = nx * k * sq * (w / 2) + w / 2, ny * k * (h / 2) + h / 2
        f = cv2.remap(f, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        g = f.mean(axis=2, keepdims=True)
        f = 0.55 * f + 0.45 * g * np.float32([0.85, 0.95, 1.15])         # 染蓝灰
        band = np.zeros(h, np.float32)
        for b in range(8):                                               # 8 条水平亮带
            y0 = int(h * (0.08 + b * 0.115)); band[max(0, y0 - 3):y0 + 3] = 1
        band = np.convolve(band, np.ones(5) / 5, 'same')
        f = f + band[:, None, None] * np.float32([150, 180, 220])
        return np.clip(f, 0, 255).astype(np.uint8)
    m = subj[..., None] if subj is not None else np.zeros((h, w, 1), np.float32)
    out = f * m * (1.0 if i == 2 else 0.5)
    if i == 3:
        cv2.circle(out, (w // 2, h // 2), max(3, w // 80), (255, 255, 255), -1, lineType=cv2.LINE_AA)
        out = cv2.GaussianBlur(out, (0, 0), 1.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def decode_slot(clip, t_in, n, crop, zoom, look, w, h, push=0.0):
    vf = slot_vf(clip, t_in, n / FPS, crop, zoom, look, w, h, push) + ',tpad=stop_mode=clone:stop_duration=5,format=rgb24'
    p = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{max(0, t_in):.3f}', '-i', clip['path'], '-vf', vf,
                        '-frames:v', str(n), '-f', 'rawvideo', '-'], capture_output=True)
    if p.returncode: raise RuntimeError(p.stderr.decode()[-500:])
    arr = np.frombuffer(p.stdout, np.uint8)
    got = arr.size // (w * h * 3)
    frames = list(arr[:got * w * h * 3].reshape(got, h, w, 3))
    while len(frames) < n: frames.append(frames[-1])
    return frames


def track(frames, f0, pt, radius):
    """从第 f0 帧的 pt 点开始，用光流跟踪周围特征点，返回每帧的位置（f0 之前沿用起点）。"""
    pos = [np.array(pt, np.float32)] * len(frames)
    g0 = cv2.cvtColor(frames[f0], cv2.COLOR_RGB2GRAY)
    mask = np.zeros_like(g0); cv2.circle(mask, (int(pt[0]), int(pt[1])), int(radius), 255, -1)
    p0 = cv2.goodFeaturesToTrack(g0, 40, 0.01, 6, mask=mask)
    if p0 is None: return pos
    cur = np.array(pt, np.float32)
    prev = g0
    for i in range(f0 + 1, len(frames)):
        g = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None, winSize=(31, 31), maxLevel=3)
        ok = st.reshape(-1) == 1
        if ok.sum() < 4: pos[i] = cur.copy(); prev = g; continue
        dxy = np.median((p1[ok] - p0[ok]).reshape(-1, 2), axis=0)
        cur = cur + dxy
        pos[i] = cur.copy()
        p0 = p1[ok].reshape(-1, 1, 2); prev = g
    # 轻微平滑，去掉光流抖动（涂鸦本身的手绘抖动另算）
    arr = np.array(pos)
    for k in range(1, len(arr)):
        arr[k] = arr[k - 1] * 0.35 + arr[k] * 0.65 if k > f0 else arr[k]
    return list(arr)


def place(layer, img, anchor_frac, xy):
    x = int(xy[0] - img.width * anchor_frac[0]); y = int(xy[1] - img.height * anchor_frac[1])
    layer.alpha_composite(img, (x, y)) if 0 <= x and 0 <= y and x + img.width <= layer.width and y + img.height <= layer.height \
        else paste_clip(layer, img, x, y)


def fit_inside(img, anchor_frac, xy, w, h, margin=0.03):
    """片名这类必须整段完整露出的字：按字的实际笔画范围（去掉透明边）左右夹进画面、留 3% 边，宽了就等比缩小。返回 place 的参数。"""
    bb = img.getbbox()
    if not bb: return img, anchor_frac, xy
    room = (1 - 2 * margin) * w
    if bb[2] - bb[0] > room:
        k = room / (bb[2] - bb[0])
        img = img.resize((max(1, int(img.width * k)), max(1, int(img.height * k))), Image.LANCZOS)
        bb = img.getbbox() or (0, 0, img.width, img.height)
    x0 = xy[0] - img.width * anchor_frac[0]
    dx = max(0.0, margin * w - (x0 + bb[0])) - max(0.0, (x0 + bb[2]) - (1 - margin) * w)
    return img, anchor_frac, (xy[0] + dx, xy[1])


def paste_clip(layer, img, x, y):
    box = (max(0, x), max(0, y), min(layer.width, x + img.width), min(layer.height, y + img.height))
    if box[2] <= box[0] or box[3] <= box[1]: return
    sub = img.crop((box[0] - x, box[1] - y, box[2] - x, box[3] - y))
    layer.alpha_composite(sub, (box[0], box[1]))


def border_layer(style, w, h):
    if not style: return None
    scale, rad = ov.border_mask(style)
    m = Image.new('L', (w, h), 255)
    iw, ih = int(w * scale), int(h * scale)
    ImageDraw.Draw(m).rounded_rectangle([(w - iw) // 2, (h - ih) // 2, (w + iw) // 2, (h + ih) // 2], radius=int(rad * w / W), fill=0)
    lay = Image.new('RGBA', (w, h), (0, 0, 0, 255)); lay.putalpha(m)
    return lay


class SlotCtx:
    """一个镜头位渲染时的全部材料：加好运镜的画面（转场会原地改）、前后余量帧、蒙版、叠加元素轨迹。"""
    def __init__(self, s, ps, clip, frames, pre, post, mats, masks, w, h):
        self.s, self.ps, self.clip = s, ps, clip
        self.frames, self.pre, self.post, self.mats, self.masks = frames, pre, post, mats, masks
        self.w, self.h, self.n = w, h, len(frames)
        self.items = []
        self.fg_extra = {}          # 转场贴进来的主体，也算前景

    def mask(self, name, k, feather=0):
        mat = self.mats[min(k, len(self.mats) - 1)] if self.mats is not None else None
        return layers.mask_at(self.masks, name, k, mat, self.w, self.h, feather)


FG_LABELS = ['tree trunk', 'pillar', 'person', 'tree', 'street lamp', 'traffic light']


def spec_name(tk):
    return f"{tk.spec['id']} {op.NAMES.get(tk.spec['id'], '')}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work'); ap.add_argument('--preview', action='store_true')
    a = ap.parse_args()
    a.work = os.path.abspath(a.work)                  # 视觉识别子进程按绝对路径读帧
    plan = load_json(os.path.join(a.work, 'edit_plan.json'))
    tpl = load_template(plan['template'])
    music = template_music(plan['template'])
    foot = {c['id']: c for c in load_json(os.path.join(a.work, 'footage.json'))['clips']}
    sc = 0.5 if a.preview else 1.0
    w, h = int(W * sc), int(H * sc)
    look = dict(tpl['look'], ev=film_ev(plan, tpl, foot))      # 整片统一调低曝光
    print(f"曝光：整片统一 {look['ev']:+.2f} 档（其他参数不动）", flush=True)
    cv = layers.Canvas(layers.canvas_spec(tpl, plan), sc)
    ow, oh = cv.size if cv.size else (w, h)
    name = plan.get('name') or 'ODD'
    os.makedirs(os.path.join(a.work, 'out'), exist_ok=True)
    stamp = time.strftime('%m%d-%H%M')
    vid_tmp = os.path.join(a.work, 'out', '_video.mp4')
    final = os.path.join(a.work, 'out', f"{plan['template']}_{stamp}{'_preview' if a.preview else ''}.mp4")
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{ow}x{oh}', '-r', str(FPS),
                            '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast' if a.preview else 'medium',
                            '-crf', '23' if a.preview else '17', '-pix_fmt', 'yuv420p', vid_tmp], stdin=subprocess.PIPE)
    slots_t = tpl['slots']
    if plan.get('until'):                  # 只渲染前几秒（检查开场用）
        slots_t = [x for x in slots_t if x['t0'] < plan['until']]
    film_dur = slots_t[-1]['t1']
    plan_slots = {s['i']: s for s in plan['slots']}
    border = border_layer(tpl['look'].get('border'), w, h)
    wm = None; wm_y = 0.985
    if tpl['look'].get('watermark'):
        st = tpl['look']['watermark']
        txt = (tpl['look'].get('watermark_text') or ('{name} MOMENT' if st == 'spaced_caps' else '{name}')).format(name=name)
        wm = ov.watermark(txt, st); wm_y = tpl['look'].get('watermark_y') or ov.WATERMARK_Y.get(st, 0.985)
        k_ = sc * tpl['look'].get('watermark_scale', 1.0)          # 各模板原片水印大小不同（一年秋大 20%、富士山下大 35%）
        if k_ != 1: wm = wm.resize((max(1, int(wm.width * k_)), max(1, int(wm.height * k_))), Image.LANCZOS)
    phook = plan.get('hook', {})
    hook = dict(tpl.get('hook', {}), **{k: phook[k] for k in ('type', 't0', 't1') if k in phook})   # 开场可换成任意开场库里的

    def S(img):            # 预览模式下叠加元素同比缩小
        return img if sc == 1 else img.resize((max(1, int(img.width * sc)), max(1, int(img.height * sc))), Image.LANCZOS)

    # ---------- 转场：计划里写的优先，否则用模板原片的转场（plan.template_transitions=false 可全部关掉） ----------
    use_tpl_tr = plan.get('template_transitions', True)
    trans = {}
    for s in slots_t:
        sp = (plan.get('transitions') or {}).get(str(s['i']))
        if sp is None and use_tpl_tr: sp = s.get('trans_in')
        if sp and sp.get('id', 'hard') != 'hard': trans[s['i']] = sp

    # B23 首尾循环：这个镜头位改用开头镜头入点之前的画面，循环播放时无缝接回 0 秒
    for i, sp in list(trans.items()):
        if sp['id'] == 'B23':
            s0, s_ = plan_slots[slots_t[0]['i']], next(x for x in slots_t if x['i'] == i)
            back = s_['dur']
            plan_slots[i] = dict(plan_slots[i], clip=s0['clip'], crop=s0.get('crop', [0.5, 0.45]), zoom=s0.get('zoom', 1.0),
                                 **{'in': round(max(0.0, s0['in'] - back), 3)})
            del trans[i]
    # 不让成片糊：按素材清晰度把跳切放大、缓推压到不糊的倍数，剩下的倍数留给运镜（蒙版、缩略图和成片都用压过的值）
    mag_left = {}
    for s in slots_t:
        ps = plan_slots[s['i']]
        z, p_, mag_left[s['i']] = sharp_caps(foot[ps['clip']], ps['in'], s['dur'], ps.get('zoom', 1.0), ps.get('push', s.get('push', 0.0)))
        if z < ps.get('zoom', 1.0) - 1e-3 or p_ < ps.get('push', s.get('push', 0.0)) - 1e-3:
            print(f"镜头位 {s['i']:02d} {ps['clip']} 素材不够清楚：放大 {ps.get('zoom', 1.0):.2f}→{z:.2f}，缓推 {ps.get('push', s.get('push', 0.0)):.2f}→{p_:.2f}", flush=True)
        plan_slots[s['i']] = dict(ps, zoom=z, push=p_)
    # ---------- 蒙版：转场、遮挡、特效、计划里声明的，统一提前抠好 ----------
    need = {s['i']: dict(plan_slots[s['i']].get('masks') or {}) for s in slots_t}
    for i, sp in trans.items():
        pn, nn = tr.NEEDS.get(sp['id'], ((), ()))
        if sp['id'] == 'B23': continue
        for nm in nn: need[i].setdefault(nm, {'labels': ['person', 'dog', 'cat', 'cup', 'bottle', 'car', 'bicycle', 'toy']})
        for nm in pn:
            if i - 1 in need: need[i - 1].setdefault(nm, {'labels': ['person', 'dog', 'cat', 'cup', 'bottle', 'car', 'bicycle', 'toy']})
    for s in slots_t:
        if any(e.get('id') in fx.NEEDS_MASK for e in fx.slot_effects(s, plan_slots[s['i']], plan)):
            need[s['i']].setdefault('subject', {'labels': ['person', 'dog', 'cat', 'cup', 'bottle', 'car', 'bicycle', 'toy']})
        if any(e.get('id') == 'C6' for e in fx.slot_effects(s, plan_slots[s['i']], plan)):
            need[s['i']].setdefault('shatter', {'labels': list(fx.SHATTER_LABELS)})
    if hook.get('anchor') == 'subject_top':          # 片名立在列车顶上要抠第一镜的主体
        need[slots_t[0]['i']].setdefault('subject', {'labels': ['train', 'tram', 'bus', 'car', 'truck', 'person', 'boat']})
    if tpl.get('end_crt'):                           # 老电视关机收尾要留下最后一镜的主体
        need[slots_t[-1]['i']].setdefault('subject', {'labels': ['person', 'dog', 'cat', 'cup', 'bottle', 'car', 'bicycle', 'toy']})
    for s in slots_t:
        ps = plan_slots[s['i']]
        if any(o.get('z') == 'behind' for o in ps.get('overlays', [])) or (phook.get('behind') and s['t0'] < hook.get('t1', 0)):
            need[s['i']].setdefault('fg', {'labels': FG_LABELS})
    # 每个镜头位前后要多解几帧（叠化、主体留在下一镜要用镜头位之外的真实画面），蒙版也要覆盖到这些帧
    post_n = {s['i']: tr.handles(trans.get(s['i'] + 1))[0] for s in slots_t}
    pre_n = {s['i']: tr.handles(trans.get(s['i']))[1] for s in slots_t}
    # ---------- 开场和大包装轨道（openers/）：定位到镜头位，登记要抠的轮廓和要找的物体 ----------
    order = [s['i'] for s in slots_t]
    def slot_at(t): return next((j for j, s in enumerate(slots_t) if s['t0'] <= t < s['t1']), len(slots_t) - 1)
    ps0 = plan_slots[order[min(1, len(order) - 1)]]
    cover = decode_slot(foot[ps0['clip']], ps0['in'], 1, ps0.get('crop', [0.5, 0.45]), ps0.get('zoom', 1.0), look, 300, 400)[0][50:350]
    env = dict(w=w, h=h, tpl=tpl, plan=plan, cover=cover)
    tracks = []
    for spec in op.collect(tpl, plan):
        tk = op.REGISTRY[spec['id']](spec, env); tk.s0 = slot_at(spec['t0']); tracks.append(tk)
        for rel, nd in tk.NEEDS.items():
            if tk.s0 + rel < len(order):
                for nm, sp in nd.items(): need[order[tk.s0 + rel]].setdefault(nm, dict(sp))
    # 模板或计划里写了、代码还没实现的效果：渲染照常进行，但要在日志里说清楚跳过了什么
    miss = {}
    for s in slots_t:
        es = list(plan_slots[s['i']].get('effects') or [])
        if plan.get('template_effects', True): es += list(s.get('effects') or [])
        for e in es:
            eid = e.get('id')
            if eid and eid not in fx.REGISTRY and eid not in op.REGISTRY: miss[eid] = miss.get(eid, 0) + 1
    if miss: print('未实现，已跳过：' + '、'.join(f'{k}×{v}' if v > 1 else k for k, v in sorted(miss.items())))
    det_items = {}
    for tk in tracks:
        for rel in tk.DETECT:
            if tk.s0 + rel < len(order):
                si = order[tk.s0 + rel]; ps_ = plan_slots[si]
                det_items[si] = (si, foot[ps_['clip']], ps_['in'], ps_.get('crop', [0.5, 0.45]), ps_.get('zoom', 1.0))
    found = layers.detect_slots(a.work, list(det_items.values()),
                                lambda c, t_in, n, crop, zoom, w_, h_: decode_slot(c, t_in, n, crop, zoom, look, w_, h_)) if det_items else {}
    for tk in tracks:
        for rel, labs in tk.DETECT.items():
            if tk.s0 + rel < len(order):
                objs = [o for o in found.get(order[tk.s0 + rel], []) if o['label'] in labs]
                objs.sort(key=lambda o: (labs.index(o['label']), -o['conf']))
                tk.found[rel] = objs
        print(f"开场/包装 {spec_name(tk)}：{tk.t0:.2f}-{tk.t1:.2f}s", flush=True)

    jobs = []
    for s in slots_t:
        if not need[s['i']]: continue
        ps = plan_slots[s['i']]
        jobs.append((s['i'], foot[ps['clip']], ps['in'], fr(s['t1']) - fr(s['t0']) + post_n[s['i']], ps.get('crop', [0.5, 0.45]),
                     ps.get('zoom', 1.0), need[s['i']]))
    all_masks = layers.prepare(a.work, jobs, lambda c, t_in, n, crop, zoom, w_, h_: decode_slot(c, t_in, n, crop, zoom, look, w_, h_))
    if jobs and not all_masks:
        print('提示：没装识别环境（scripts/setup_vision.sh），需要抠轮廓的转场和遮挡自动退回简单版本', flush=True)

    thumbs = {}
    card_img = S(ov.kraft_card(plan.get('card') or ['我平凡', '也更爱自由', f'{name}.'])) if tpl.get('card') else None
    used_tr = {}

    def build(s):
        """解码一个镜头位（含转场要的前后余量帧），加运镜，算好叠加元素的轨迹。"""
        ps = plan_slots[s['i']]
        clip = foot[ps['clip']]
        n = fr(s['t1']) - fr(s['t0'])
        pre, post = min(pre_n[s['i']], int(ps['in'] * FPS)), post_n[s['i']]
        allf = decode_slot(clip, ps['in'] - pre / FPS, n + pre + post, ps.get('crop', [0.5, 0.45]), ps.get('zoom', 1.0), look, w, h,
                           ps.get('push', s.get('push', 0.0)))      # 模板写了 push：素材自己不推时整段数码前推（此刻开场小巷）
        strength = ps.get('motion_strength', plan.get('motion_strength', 1.0))
        mats = motion_matrices(s.get('motion'), n, w, h, strength, focus=ps.get('focus'), max_mag=mag_left[s['i']])
        if mats is not None:
            full = [mats[0]] * pre + mats + [mats[-1]] * post
            allf = apply_motion(allf, full)
        ctx = SlotCtx(s, ps, clip, allf[pre:pre + n], allf[:pre], allf[pre + n:], mats, all_masks.get(s['i']), w, h)
        thumbs[s['i']] = Image.fromarray(ctx.frames[0])
        frames = ctx.frames
        for o in ps.get('overlays', []):
            t_on = o.get('t', 0.08); k0 = min(n - 1, fr(t_on))
            k1 = n if o.get('dur') is None else min(n, k0 + fr(o['dur']))
            def to_motion(xy):
                if mats is None: return xy
                A = mats[k0]; return (A[0, 0] * xy[0] + A[0, 1] * xy[1] + A[0, 2], A[1, 0] * xy[0] + A[1, 1] * xy[1] + A[1, 2])
            extra = None
            if o.get('plane'):
                # 贴在平面上：四个角先换算到运镜后的画面，再逐帧跟踪这块平面
                quad = [to_motion((x * w, y * h)) for x, y in o['plane']]
                extra = layers.plane_track(frames, quad, k0)
                path = [np.mean(q, axis=0) for q in extra]
            else:
                xy = to_motion((o['at'][0] * w, o['at'][1] * h))
                path = track(frames, k0, xy, 110 * sc) if o.get('track', True) else [np.array(xy)] * n
            if o['kind'] in ('dashed_outline', 'cutout_pop') and o.get('mask') and os.path.exists(o['mask']):
                m = Image.open(o['mask']).convert('L').resize((w, h))
                if mats is not None:
                    m = Image.fromarray(cv2.warpAffine(np.array(m), mats[k0], (w, h), flags=cv2.INTER_LINEAR))
                if o['kind'] == 'dashed_outline':
                    extra = ov.mask_contour(m, w, h, grow=int(10 * sc))
                else:
                    k1 = min(k1, k0 + fr(0.7))          # 贴纸飞入落位后停 0.5 秒就消失，露出真实主体
                    extra = ov.cutout_sticker(frames[k0], m, border=int(12 * sc))
            ctx.items.append((o, k0, k1, path, extra))
        ctx.hook_path, ctx.hook_anchor = None, False
        if s['i'] == 0 and hook.get('anchor') == 'subject_top':
            # 片名立在主体（列车）顶上：每帧取主体蒙版的顶边中点，平滑后当片名底边中点
            pts = []
            for k in range(n):
                m_ = ctx.mask('subject', k)
                if m_ is None or (m_ > 0.5).sum() < 0.01 * m_.size: pts.append(None); continue
                ys_, xs_ = np.nonzero(m_ > 0.5); top_ = np.percentile(ys_, 2)
                pts.append((float(np.median(xs_[ys_ <= top_ + 0.03 * h])), float(top_)))
            ok_ = [q for q in pts if q is not None]
            if len(ok_) >= 0.4 * n:
                ii = np.arange(n); g_ = np.array([q is not None for q in pts])
                xs_ = np.interp(ii, ii[g_], [q[0] for q in ok_]); ys_ = np.interp(ii, ii[g_], [q[1] for q in ok_])
                kern = np.ones(5) / 5
                xs_ = np.convolve(np.pad(xs_, 2, mode='edge'), kern, 'valid'); ys_ = np.convolve(np.pad(ys_, 2, mode='edge'), kern, 'valid')
                ctx.hook_path, ctx.hook_anchor = [np.array((x_, y_)) for x_, y_ in zip(xs_, ys_)], True
                print('开场片名立在主体顶上，跟着主体走', flush=True)
        if ctx.hook_path is None and s['role'] == 'hook' and phook.get('track') and s['i'] == 0:
            xy = (phook['at'][0] * w, phook['at'][1] * h)
            ctx.hook_path = track(frames, min(n - 1, fr(hook.get('t0', 0) - s['t0'])), xy, 140 * sc)
        ctx.fx_notes = fx.apply(ctx, fx.slot_effects(s, ps, plan), FPS)      # 叠加元素轨迹按原画面算好之后再改画面
        idx = order.index(s['i'])
        ctx.tracks = [(tk, idx - tk.s0) for tk in tracks if tk.t0 < s['t1'] and tk.t1 > s['t0'] and idx >= tk.s0]
        for tk, rel in ctx.tracks: tk.slot_ready(ctx, rel)
        return ctx

    def draw_item(o, k, k0, path, extra, dst):
        if o['kind'] == 'dashed_outline':
            if extra is not None:
                d0 = path[k] - path[k0]
                dst.alpha_composite(ov.dashed_outline(extra, (k - k0) / FPS, w, h, dx=float(d0[0]), dy=float(d0[1]),
                                                      width=max(3, int(6 * sc)), dash=int(26 * sc), gap=int(16 * sc)))
            return
        if o['kind'] == 'cutout_pop':
            if extra is not None and extra[0] is not None:
                st, c0 = extra
                d0 = path[k] - path[k0]
                place(dst, ov.sticker_pop(st, (k - k0) / FPS), (0.5, 0.5), (c0[0] + d0[0], c0[1] + d0[1]))
            return
        if o['kind'] == 'plane_text':
            img = ov.plane_text(o.get('text', ''), size=o.get('size', 120), color=tuple(o.get('color', [255, 255, 255])) + (255,))
            dst.alpha_composite(layers.warp_to_quad(img, extra[k], w, h))
            return
        kw = {}
        if o['kind'] == 'handwrite_word': kw = dict(text=o.get('text', '花'), color=tuple(o.get('color', [170, 90, 220])) + (255,))
        if o['kind'] == 'speech': kw = dict(text=o.get('text', '喵~'))
        img, anc = ov.doodle(o['kind'], (k - k0) / FPS, scale=o.get('scale', 1.0) * sc, **kw)
        if o.get('plane') and extra is not None:
            q = np.array(extra[k]); cw_ = np.linalg.norm(q[1] - q[0])
            img = img.resize((max(1, int(cw_)), max(1, int(cw_ * img.height / img.width))))
            dst.alpha_composite(layers.warp_to_quad(img, extra[k], w, h))
            return
        place(dst, img, anc, path[k])

    def emit(ctx):
        """把一个镜头位合成并写出：底片（转场已改好）→ 前景后面的字和贴纸 → 前景遮挡 → 最上层叠加 → 水印边框 → 画幅。"""
        s, ps = ctx.s, ctx.ps
        f0, n = fr(s['t0']), ctx.n
        for k, fimg in enumerate(ctx.frames):
            t = (f0 + k) / FPS
            ts = k / FPS
            layer = Image.new('RGBA', (w, h), (0, 0, 0, 0))
            behind = Image.new('RGBA', (w, h), (0, 0, 0, 0))
            # 开场钩子（hook.behind = 夹在前景后面）
            hl = behind if phook.get('behind') else layer
            if hook and hook.get('t0', 0) <= t < hook.get('t1', 0):
                ht = t - hook['t0']
                at = phook.get('at', [0.5, 0.3])
                xy = ctx.hook_path[k] if ctx.hook_path is not None else (at[0] * w, at[1] * h)
                if hook['type'] == 'title_3d':
                    gr = hook.get('grow')                 # 接力：片名立在进站列车车顶，跟着车靠近从 grow[0] 长到 grow[1] 画宽
                    wd = (gr[0] + (gr[1] - gr[0]) * min(1.0, ht / max(0.1, hook['t1'] - hook['t0']))) if gr else phook.get('width', 0.62)
                    img = S(ov.title_3d(f'{name.title()} Moment', ht, width_px=int(wd * W), angle=phook.get('angle', hook.get('angle', -6)),
                                        rtl=hook.get('rtl', False), outline=hook.get('outline', 0), depth=hook.get('depth', 14)))
                    place(hl, *fit_inside(img, (0.5, 1.0) if ctx.hook_anchor else (0.5, 0.5), xy, w, h))
                elif hook['type'] == 'title_stack':
                    place(hl, S(ov.title_stack([name.upper(), 'MOMENT'], ht, width_px=W)), (0.5, 0.5), (w / 2, xy[1]))
                elif hook['type'] == 'city_ring':
                    if s['i'] == 0:
                        if plan.get('city'):              # 没有城市名就不写（不能拿署名冒充城市）
                            place(hl, S(ov.city_text(plan['city'], ht, width_px=int(phook.get('width', 0.55) * W))), (0.5, 0.5), xy)
                    else:
                        ra = phook.get('ring_at', [0.5, 0.5])
                        back, front = ov.ring_text(f'{name.upper()} MOMENT ' * 2, ts, rx=int(phook.get('ring_rx', 0.45) * W))
                        place(layer, S(back), (0.5, 0.5), (ra[0] * w, ra[1] * h)); place(layer, S(front), (0.5, 0.5), (ra[0] * w, ra[1] * h))
                elif hook['type'] == 'now_playing':
                    # 冬日歌词 0.60 秒：从右上角带 -20° 斜角滑进来，0.45 秒内落到落点、转到约 -3°；落定后跟着画面（贴地跟踪点）走，右端出画
                    img = S(ov.now_playing(hook['song'], hook['artist'], ht, width_px=int(phook.get('width', 0.88) * W)))
                    u = 1 - (1 - min(1.0, ht / 0.45)) ** 3
                    tx_, ty_ = xy if ctx.hook_path is not None else (phook.get('at', [0.6, 0.3])[0] * w, phook.get('at', [0.6, 0.3])[1] * h)
                    sx_, sy_ = 1.1 * w, 0.05 * h
                    ang = phook.get('angle', -20) * (1 - u) + phook.get('angle_end', -3) * u
                    img = img.rotate(-ang, expand=True, resample=Image.BICUBIC)
                    place(layer, img, (0.5, 0.5), (sx_ + (tx_ - sx_) * u, sy_ + (ty_ - sy_) * u))
            # 便签：固定在屏幕同一位置，背景每半拍换
            if card_img is not None and tpl['card']['t0'] <= t < tpl['card']['t1']:
                ca = plan.get('card_at', [0.5, 0.42])
                place(layer, card_img, (0.5, 0.5), (ca[0] * w, ca[1] * h))
                if t >= tpl['card']['ticks_at']:
                    tk, _ = ov.doodle('white_ticks', t - tpl['card']['ticks_at'], scale=sc)
                    place(layer, tk, (0.2, 0.8), (ca[0] * w + card_img.width * 0.42, ca[1] * h - card_img.height * 0.42))
            # 模板的特殊位
            cue = s.get('cue')
            if cue == 'pip_preview' and ts >= s['dur'] * 0.5:
                nxt = plan_slots.get(s['i'] + 1)
                if nxt is not None and ps.get('pip_mask') and os.path.exists(ps['pip_mask']):
                    if ('pip', s['i']) not in thumbs:
                        c2 = foot[nxt['clip']]
                        f2 = decode_slot(c2, nxt['in'] + 0.1, 1, nxt.get('crop', [0.5, 0.45]), nxt.get('zoom', 1.0), look, w, h)[0]
                        thumbs[('pip', s['i'])] = ov.cutout_sticker(f2, Image.open(ps['pip_mask']), border=int(12 * sc))
                    st, _ = thumbs[('pip', s['i'])]
                    if st is not None:
                        st = st.resize((int(st.width * 0.6), int(st.height * 0.6)))
                        place(layer, ov.sticker_pop(st, ts - s['dur'] * 0.5), (0.5, 0.5), (w * 0.5, h * 0.5))
                elif nxt is not None:
                    if ('first', s['i'] + 1) not in thumbs:
                        c2 = foot[nxt['clip']]
                        thumbs[('first', s['i'] + 1)] = Image.fromarray(decode_slot(c2, nxt['in'], 1, nxt.get('crop', [0.5, 0.45]), nxt.get('zoom', 1.0), look, w, h)[0])
                    pv = thumbs[('first', s['i'] + 1)].resize((int(w * 0.42), int(h * 0.42))).convert('RGBA')
                    fr_ = Image.new('RGBA', (pv.width + int(16 * sc), pv.height + int(16 * sc)), (255, 255, 255, 255))
                    fr_.alpha_composite(pv, (int(8 * sc), int(8 * sc)))
                    k_ = ov.pop(ts - s['dur'] * 0.5, 0.15)
                    fr_ = fr_.rotate(-4, expand=True).resize((max(1, int(fr_.width * k_)), max(1, int(fr_.height * k_))))
                    place(layer, fr_, (0.5, 0.5), (w * 0.5, h * 0.45))
            if cue == 'title_big':
                place(layer, S(ov.serif_title(f'{name} MOMENT', ts, width_px=int(W * 0.8))), (0.5, 0.5),
                      (w * ps.get('text_at', [0.5, 0.45])[0], h * ps.get('text_at', [0.5, 0.45])[1]))
            # 歌词/吐槽
            for c in list(tpl.get('text_cues', [])) + list(plan.get('text_cues') or []):     # 计划里的是编排补上的歌词（载体都挂不上时印在画面干净处）
                if c['slot'] != s['i'] or not (c['t0'] <= t < c['t1']): continue
                txt = c['text']
                if txt == '{caption}':
                    txt = plan.get('caption')
                    if not txt: continue
                ct = t - c['t0']
                ta = ps.get('text_at', [0.5, 0.45])
                xy = (ta[0] * w, ta[1] * h)
                if c['kind'] == 'lyric_scatter':
                    for g, dx, dy in ov.scatter_chars(txt, ct):
                        g = S(g); place(layer, g, (0.5, 0.5), (xy[0] + dx * sc, xy[1] + dy * sc))
                else:
                    place(layer, S(ov.lyric(txt, ct, c['kind'])), (0.5, 0.5), xy)
            # 开场和大包装轨道
            for tk, rel in ctx.tracks:
                if tk.t0 <= t < tk.t1: tk.draw(ctx, rel, k, t, layer, behind)
            # 涂鸦、贴纸、平面字（z=behind 的夹在前景后面）
            for o, k0, k1, path, extra in ctx.items:
                if k0 <= k < k1:
                    draw_item(o, k, k0, path, extra, behind if o.get('z') == 'behind' else layer)
            # 前景遮挡：behind 层盖到底片上，再把前景物体的原像素放回来
            base = fimg
            if behind.getbbox():
                fg = ctx.mask('fg', k, feather=1.2 * sc)
                if k in ctx.fg_extra: fg = ctx.fg_extra[k] if fg is None else np.maximum(fg, ctx.fg_extra[k])
                base = layers.occlude(fimg, np.array(behind), fg)
            ef_ = tpl.get('end_fade')                # 片尾渐黑（苏州、此刻、富士山下）：最后几帧画面亮度线性降到 to，水印不跟着暗
            if ef_:
                left = fr(tpl['duration']) - (f0 + k)
                if left <= ef_['frames']:
                    a_ = ef_.get('to', 0.0) + (1 - ef_.get('to', 0.0)) * max(0, left - 1) / ef_['frames']
                    base = (base.astype(np.float32) * a_).astype(np.uint8)
            if tpl.get('end_crt'):
                left = fr(tpl['duration']) - (f0 + k)
                if left <= 4: base = crt_off(base, 4 - left, ctx.mask('subject', k))
            if border is not None:
                layer.alpha_composite(border)
            if wm is not None:                       # 水印在边框之上，带黑边框的模板也看得见
                place(layer, wm, (0.5, 1.0), (w / 2, h * wm_y))
            out = Image.fromarray(base).convert('RGBA'); out.alpha_composite(layer)
            enc.stdin.write(np.ascontiguousarray(cv.video(np.array(out.convert('RGB')))).tobytes())
        tr_note = (f"  特效 {'、'.join(ctx.fx_notes)}" if ctx.fx_notes else '') + (f"  转场 {used_tr[s['i']]}" if s['i'] in used_tr else '')
        print(f"镜头位 {s['i']:02d} {s['t0']:.2f}-{s['t1']:.2f}s ← {ps['clip']} @{ps['in']}s{tr_note}", flush=True)

    # 逐镜头位：解码下一个 → 执行两镜之间的转场 → 写出上一个（转场要同时改两个镜头）
    prev = None
    for s in slots_t:
        cur = build(s)
        if prev is not None:
            used = tr.apply(trans.get(s['i']), prev, cur)
            if used != 'hard': used_tr[prev.s['i']] = f"→ {used} {tr.NAMES.get(used.split('→')[0].split('(')[0], '')}"
            emit(prev)
        prev = cur
    emit(prev)

    enc.stdin.close(); enc.wait()
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', vid_tmp, '-i', music, '-map', '0:v', '-map', '1:a', '-c:v', 'copy',
                    '-c:a', 'aac', '-b:a', '256k', '-t', f"{min(tpl['duration'], film_dur):.3f}", '-movflags', '+faststart', final], check=True)
    os.remove(vid_tmp)
    print('成片：', final)


if __name__ == '__main__':
    main()

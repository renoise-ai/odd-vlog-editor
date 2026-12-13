"""手作感贴纸和涂鸦：
D13 开场从手里炸出的粉笔星星（第一人称夏日，ODD 原片）；地上的粉笔爱心走 D8 地面轨道的 chalk_heart 模式。
D14 抠图手剪贴纸（城市碎片 8.10 秒，ODD 原片）：主体抠成折线白边贴纸，带横向运动模糊飞入，钉在屏幕上，等真实物体移到贴纸下面就消失。
涂鸦纯白、无投影、无黑描边；画法在 overlays.d_sparkle_stars / d_heart_burst。"""
import math, os
import cv2
import numpy as np
from PIL import Image
from common import FPS
import overlays as ov
from openers.base import Track, paste, _mat_pt
from decor.surfaces import _krange


def _log(eid, msg): print(f"包装 {eid} {NAMES[eid]}：{msg}", flush=True)


class HandBurst(Track):
    """D13 手边炸出粉笔星星：锚点取每帧手的蒙版上沿中点（手链、手里小物的位置），整团大致跟着手走，不逐帧精确跟踪。
    星星不许盖到人脸上：手举着手机挡在脸前（对镜自拍）时，锚点只在脸外面的那截手上取；整圈星的炸开方向转到最少碰脸的角度；
    哪一帧哪颗星还是落在脸上就那一帧不画。"""
    NEEDS = {0: {'hand': {'labels': ['hand']}, 'subject': {'labels': ['cup', 'mug', 'bottle', 'phone', 'toy', 'hand', 'person']}}}
    DETECT = {0: ['person']}

    def __init__(self, spec, env):
        super().__init__(spec, env)
        self.pts = None

    def _faces(self, ctx, k0, k1):
        """每帧（加了运镜）的人脸框（像素，外扩一点）。在首、中、尾三帧上跑人脸检测（Mac 用系统 Vision，其他平台 mediapipe），
        每帧取最近那次的结果；人框里没检出脸的（侧脸、被手机挡住半张），用人框顶部当头。"""
        import tempfile, json, decorate                              # decorate 依赖 render，用到时再引，避免循环引用
        ks = sorted({k0, (k0 + k1) // 2, k1 - 1})
        det = {}
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for k in ks:
                pth = os.path.join(td, f'f{k}.jpg'); Image.fromarray(ctx.frames[k]).save(pth, quality=92); paths.append(pth)
            try:
                decorate.detect(td, paths)
                for k in ks:
                    det[k] = [f['bbox'] for f in json.load(open(os.path.join(td, f'f{k}.json'))).get('faces', [])]
            except Exception as e:                                   # 检测不可用：只靠人框顶部
                print(f'包装 D13 手边粉笔星：人脸检测没跑成（{e}），只按人框顶部避让', flush=True)
        persons = [o['box'] for o in (self.found.get(0) or []) if o['label'] in ('person', 'face')]
        out, e = {}, 0.02 * self.w
        for k in range(k0, k1):
            kn = min(ks, key=lambda q: abs(q - k))
            faces = [(f[0] * self.w, f[1] * self.h, (f[0] + f[2]) * self.w, (f[1] + f[3]) * self.h) for f in det.get(kn, [])]
            for b in persons:
                x0, y0 = _mat_pt(ctx, k, (b[0] * self.w, b[1] * self.h)); x1, y1 = _mat_pt(ctx, k, (b[2] * self.w, b[3] * self.h))
                hb = (x0 + 0.15 * (x1 - x0), y0, x1 - 0.15 * (x1 - x0), y0 + 0.3 * (y1 - y0))
                if not any(hb[0] < (f[0] + f[2]) / 2 < hb[2] and y0 - 0.05 * self.h < (f[1] + f[3]) / 2 < y0 + 0.45 * (y1 - y0) for f in faces):
                    faces.append(hb)
            out[k] = [(f[0] - e, f[1] - e, f[2] + e, f[3] + e) for f in faces]
        return out

    def slot_ready(self, ctx, rel):
        if rel != 0: return
        k0, k1 = _krange(ctx, self.t0, self.t1)
        self.faces = self._faces(ctx, k0, k1)
        q = 4
        def anchors(name):
            out = []
            for k in range(k0, k1):
                m = ctx.mask(name, k)
                if m is None or (m > 0.5).sum() < 0.002 * m.size: out.append(None); continue
                ys, xs = np.nonzero(m > 0.5)
                top = ys <= np.percentile(ys, 25)
                a = (float(xs[top].mean()), float(np.percentile(ys, 12)))
                if self.faces[k]:
                    # 手举在脸前（对镜自拍举手机）：炸点挪到同一个主体上离脸够远（一颗长大的星 + 起跳距离）、又离原炸点最近的地方，通常是手腕、手背
                    fm = np.ones((self.h // q, self.w // q), np.uint8)
                    for x0, y0, x1, y1 in self.faces[k]: fm[max(0, int(y0 / q)):max(0, int(y1 / q)), max(0, int(x0 / q)):max(0, int(x1 / q))] = 0
                    far = cv2.distanceTransform(fm, cv2.DIST_L2, 3) * q >= 0.12 * self.w
                    ok = far & (cv2.resize(m, (fm.shape[1], fm.shape[0]), interpolation=cv2.INTER_AREA) > 0.5)
                    if not ok.any(): ok = far
                    if ok.any() and not far[min(int(a[1] / q), fm.shape[0] - 1), min(int(a[0] / q), fm.shape[1] - 1)]:
                        yy, xx = np.nonzero(ok); i = np.argmin((xx * q - a[0]) ** 2 + (yy * q - a[1]) ** 2)
                        a = (float(xx[i] * q), float(yy[i] * q))
                out.append(a)
            return out
        src = '手'
        pts = anchors('hand')
        if sum(p is not None for p in pts) < max(2, 0.3 * len(pts)):
            pts, src = anchors('subject'), '手里的东西'           # 抠不到手：从手持的杯子、玩偶上沿炸开
        ok = [p for p in pts if p is not None]
        if len(ok) < max(2, 0.3 * len(pts)):
            pts, ok, src = [(0.5 * self.w, 0.62 * self.h)] * (k1 - k0), [1], '画面中下部（没抠到手和手持物）'
        xs = np.array([p[0] if p else np.nan for p in pts]); ys = np.array([p[1] if p else np.nan for p in pts])
        idx = np.arange(len(pts)); good = ~np.isnan(xs)
        xs = np.interp(idx, idx[good], xs[good]); ys = np.interp(idx, idx[good], ys[good])
        # 整团跟着手慢慢走：位置做重平滑，只取手的大致移动
        kern = np.ones(9) / 9
        xs = np.convolve(np.pad(xs, 4, mode='edge'), kern, 'valid'); ys = np.convolve(np.pad(ys, 4, mode='edge'), kern, 'valid')
        self.k0, self.pts = k0, list(zip(xs, ys))
        # 炸开方向：整圈转 0-60°（6 颗星均布，转一格就回到原样），挑星星压到脸最少的角度
        def hits(rot):
            n = 0.0
            for i, k in enumerate(range(k0, k1)):
                for st in ov.sparkle_star_layout((k - k0) / FPS, rot=rot):
                    if st is not None: n += self._on_face(self.pts[i], st, k)
            return n
        self.rot = min(np.linspace(0, math.pi / 3, 8, endpoint=False), key=hits)
        nf = sum(len(v) > 0 for v in self.faces.values())
        _log('D13', f'粉笔星从{src}炸开' + (f'，避开人脸（炸开方向转 {math.degrees(self.rot):.0f}°，落到脸上的星那一帧不画）' if nf else ''))

    def _on_face(self, anchor, st, k):
        """这颗星（中心、半径按 1080 宽画面）有没有压到第 k 帧的人脸。"""
        x, y, r = anchor[0] + st[0] * self.S, anchor[1] + st[1] * self.S, 0.8 * st[2] * self.S
        return any(x0 - r < x < x1 + r and y0 - r < y < y1 + r for x0, y0, x1, y1 in self.faces.get(k, ()))

    def draw(self, ctx, rel, k, t, top, behind):
        if rel != 0 or self.pts is None: return
        i = min(max(0, k - self.k0), len(self.pts) - 1)
        lay = ov.sparkle_star_layout(t - self.t0, rot=self.rot)
        hide = {j for j, st in enumerate(lay) if st is not None and self._on_face(self.pts[i], st, k)}
        img, _ = ov.doodle('sparkle_stars', t - self.t0, scale=self.S, wobble=False, rot=self.rot, hide=hide)
        paste(top, img, self.pts[i])


def cut_sticker(frame, m, S, seed=0):
    """手剪贴纸：主体外扩一圈白边，外轮廓用粗折线逼近、每个折点随机外推，白边宽 12-25px 不等；纯白、无投影。
    返回 (RGBA 贴纸, 贴纸中心在画面里的坐标) 或 (None, None)。"""
    b = (m > 0.5).astype(np.uint8)
    if b.sum() < 50: return None, None
    cs, _ = cv2.findContours(cv2.dilate(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(25 * S) | 1,) * 2)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    poly = cv2.approxPolyDP(c, 9 * S, True)[:, 0].astype(np.float32)
    ctr = poly.mean(axis=0); rng = np.random.default_rng(seed)
    d = poly - ctr; n = np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
    poly = poly + d / n * rng.uniform(0, 12 * S, (len(poly), 1))         # 剪刀走得不匀：外推 0-12px，叠上 12px 底边就是 12-25px
    outer = np.zeros_like(b); cv2.fillPoly(outer, [poly.astype(np.int32)], 1)
    outer = np.maximum(outer, b)
    ys, xs = np.nonzero(outer)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    rgba = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
    rgba[..., :3] = 255; rgba[..., 3] = outer[y0:y1, x0:x1] * 255
    inner = b[y0:y1, x0:x1] > 0
    rgba[inner, :3] = frame[y0:y1, x0:x1][inner]
    return Image.fromarray(rgba), ((x0 + x1) / 2, (y0 + y1) / 2)


class CutoutSticker(Track):
    """D14 抠图手剪贴纸：原片是镜头往前移，贴纸先钉在屏幕上，等真实物体移到贴纸下面、和贴纸严丝合缝的那一帧贴纸消失。
    所以贴纸要从「到位帧」抠：取镜头位约 85% 处（原片 9.45/9.67 秒）有主体蒙版的那一帧，用那一帧的画面和蒙版做贴纸，钉在那一帧主体的位置；
    前 3 帧从左边带重横向运动模糊滑进来，不转不回弹，一直钉着，到位帧硬切消失，这时底下的真实主体正好接上。"""
    NEEDS = {0: {'subject': {'labels': ['person', 'dog', 'cat', 'cup', 'mug', 'bottle', 'toy', 'statue', 'car', 'bicycle']}}}
    FLY = 3

    def __init__(self, spec, env):
        super().__init__(spec, env)
        self.st = None

    def slot_ready(self, ctx, rel):
        if rel != 0: return
        k0, k1 = _krange(ctx, self.t0, self.t1)
        ok, inside = [], []
        for k in range(min(k1, k0 + self.FLY + 8), k1):
            m = ctx.mask('subject', k)
            if m is None or (m > 0.5).sum() < 0.01 * m.size: continue
            ok.append(k)
            xs = np.nonzero((m > 0.5).any(axis=0))[0]
            if xs.min() > 0.03 * self.w and xs.max() < 0.97 * self.w: inside.append(k)   # 主体整个在画里，贴纸不会被画框切掉
        if not ok:
            _log('D14', '这一镜没抠到主体，贴纸不贴'); return
        ka = min(inside or ok, key=lambda k: abs(k - (k0 + 0.85 * (k1 - k0))))      # 到位帧
        img, pin = cut_sticker(ctx.frames[ka], ctx.mask('subject', ka), self.S)
        if img is None: _log('D14', '主体太小，贴纸不贴'); return
        self.st = dict(img=img, pin=pin, k0=k0, off=ka)
        _log('D14', f"取第 {ka - k0} 帧的主体做手剪贴纸，飞入后钉在那一帧主体的位置，第 {ka - k0} 帧实物接上后消失")

    def draw(self, ctx, rel, k, t, top, behind):
        st = self.st
        if rel != 0 or st is None or not st['k0'] <= k < st['off']: return
        i = k - st['k0']; img = st['img']
        x, y = st['pin']
        if i < self.FLY:                                                 # 横向滑入 + 运动模糊
            u = (i + 1) / self.FLY
            dx = (1 - u) * (x + img.width)
            L = int(max(3, 0.35 * dx))
            a = np.array(img); kern = np.zeros((1, L), np.float32); kern[0] = 1 / L
            img = Image.fromarray(cv2.filter2D(np.pad(a, ((0, 0), (L, L), (0, 0))), -1, kern))
            x -= dx
        paste(top, img, (x, y))


REGISTRY = {'D13': HandBurst, 'D14': CutoutSticker}
NAMES = {'D13': '手边粉笔星', 'D14': '抠图手剪贴纸'}

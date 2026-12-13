"""苏州河（a2_suzhou）的开场轨道：A3 三字贴纸标题（带吊线、水面倒影）、A11「正在播放」小组件。
逐帧依据：逐帧记录/audit_river-title.md（原片 f0-f119，30fps，3:4 画面 1080×1440）。"""
import math
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from common import FPS, find_font
import props
import effects as fx
import layers
from .base import Track, ease_out, ease_in_out, interp_track, paste, _mat_pt, _mat_scale, _box_center, song_parts


def _face(cands, size):
    """按顺序找字体：(文件名通配, 字重全名或 None)，ttc 里按全名挑字重。"""
    for pat, name in cands:
        try: p = find_font(pat)
        except FileNotFoundError: continue
        if name is None: return ImageFont.truetype(p, int(size))
        for i in range(32):
            try: f = ImageFont.truetype(p, int(size), index=i)
            except OSError: break
            if ' '.join(f.getname()) == name: return f
    return ImageFont.truetype(find_font('ZCOOLKuaiLe*', 'PingFang.ttc'), int(size))


# ======================================================================
# A3 苏州河：三字贴纸标题
# ======================================================================

# 每个字的中心 (x, y)（3:4 画面归一化）、倾角（顺时针为正）、缩放（相对悬停段），按原片帧号。f3-f55 是逐帧模板匹配实测：
# 拿 f24 的三个字当模板，逐帧搜位置、旋转、缩放（匹配度 0.95-1.0；河 f3-f13 被树干挡住，位置沿用网格量值、倾角取 f14-f16 实测）。
# 落定后有一次明显回弹（f16-f40，每帧一个关键帧）：
#   苏 f23 到最低 → f28 弹回 39px@1440 → f34 再落到比第一次低 10px；倾角 +5°(f21) ↔ -17°(f28) ↔ +5°(f36)，像钟摆
#   州 f17 到最低 → f28 弹回 212px → f40 落回最低；倾角 -14°(f18) ↔ +5°(f28) ↔ -14°(f38)
#   河 f18 到最低 → f28 弹回 141px → f39 落回最低；倾角 +25°(f22) ↔ +12°(f28) ↔ +25°(f34)
# 只弹一个来回（不衰减），第二次落到底后直接接收拢飞出（f41 起）。没有压扁拉伸：x、y 两向缩放差在 ±4% 内（匹配步长 2%），只有整体缩放 0.97→1.0→1.06。
A3_KEYS = [
    [(0, (0.220, 0.075, -30, 0.97)), (3, (0.233, 0.128, -30, 0.97)), (5, (0.237, 0.189, -31, 0.97)), (7, (0.244, 0.260, -30, 0.97)), (9, (0.250, 0.332, -29, 0.97)), (11, (0.257, 0.399, -24, 0.98)),
     (13, (0.262, 0.453, -17, 0.98)), (14, (0.265, 0.474, -12, 0.98)), (15, (0.267, 0.495, -8, 0.98)), (16, (0.270, 0.513, -4, 0.98)), (17, (0.272, 0.529,  0, 0.98)), (18, (0.274, 0.542, 2, 0.98)),
     (19, (0.274, 0.551, 4, 0.99)), (20, (0.275, 0.560, 4, 0.99)), (21, (0.277, 0.566, 5, 1.00)), (22, (0.278, 0.570, 4, 1.00)), (23, (0.279, 0.571, 2, 1.00)), (24, (0.280, 0.570, -1, 1.00)),
     (25, (0.281, 0.567, -4, 1.00)), (26, (0.281, 0.561, -8, 1.00)), (27, (0.281, 0.553, -12, 1.00)), (28, (0.281, 0.544, -17, 1.01)), (29, (0.281, 0.550, -15, 1.01)), (30, (0.282, 0.560, -10, 1.02)),
     (31, (0.283, 0.568, -6, 1.02)), (32, (0.284, 0.573, -2, 1.02)), (33, (0.284, 0.578, 0, 1.02)), (34, (0.285, 0.578, 3, 1.02)), (35, (0.284, 0.578, 4, 1.03)), (36, (0.285, 0.573, 5, 1.03)),
     (37, (0.285, 0.567, 5, 1.03)), (38, (0.284, 0.559, 3, 1.04)), (39, (0.284, 0.548, 1, 1.04)), (40, (0.284, 0.534, -2, 1.04)), (41, (0.283, 0.517, -6, 1.04)), (42, (0.283, 0.496, -10, 1.04)),
     (43, (0.282, 0.474, -14, 1.05)), (44, (0.282, 0.449, -18, 1.05)), (45, (0.282, 0.420, -22, 1.05)), (47, (0.281, 0.351, -28, 1.06)), (49, (0.281, 0.271, -30, 1.06)), (51, (0.282, 0.192, -30, 1.06)),
     (53, (0.283, 0.119, -30, 1.06)), (55, (0.284, 0.056, -30, 1.04)), (58, (0.310, -0.010, -30, 1.04)), (60, (0.320, -0.060, -30, 1.04)), (62, (0.330, -0.160, -30, 1.04))],
    [(0, (0.470, 0.075, 18, 1.01)), (3, (0.480, 0.095, 18, 1.01)), (5, (0.484, 0.151, 15, 1.00)), (7, (0.487, 0.217, 13, 0.98)), (9, (0.493, 0.288, 10, 0.98)), (11, (0.499, 0.360, 6, 0.99)),
     (13, (0.503, 0.421,  0, 0.99)), (14, (0.506, 0.442, -4, 0.99)), (15, (0.509, 0.456, -8, 0.99)), (16, (0.511, 0.462, -11, 0.99)), (17, (0.513, 0.462, -13, 0.99)), (18, (0.515, 0.457, -14, 0.99)),
     (19, (0.518, 0.449, -14, 0.99)), (20, (0.521, 0.438, -13, 0.99)), (21, (0.523, 0.423, -12, 1.00)), (22, (0.525, 0.406, -10, 1.00)), (23, (0.527, 0.388, -8, 1.00)), (24, (0.530, 0.370, -5, 1.00)),
     (25, (0.533, 0.353, -3, 1.00)), (26, (0.535, 0.337,  0, 1.00)), (27, (0.537, 0.325, 2, 1.00)), (28, (0.540, 0.315, 5, 1.01)), (29, (0.540, 0.319, 3, 1.01)), (30, (0.539, 0.331, 1, 1.01)),
     (31, (0.539, 0.346, -1, 1.02)), (32, (0.539, 0.363, -3, 1.02)), (33, (0.538, 0.381, -6, 1.02)), (34, (0.538, 0.401, -8, 1.02)), (35, (0.538, 0.419, -10, 1.02)), (36, (0.537, 0.436, -12, 1.02)),
     (37, (0.537, 0.451, -13, 1.02)), (38, (0.536, 0.462, -14, 1.03)), (39, (0.536, 0.469, -13, 1.03)), (40, (0.536, 0.472, -12, 1.03)), (41, (0.536, 0.470, -9, 1.04)), (42, (0.536, 0.460, -6, 1.04)),
     (43, (0.536, 0.442, -2, 1.04)), (44, (0.536, 0.416, 2, 1.04)), (45, (0.537, 0.384, 5, 1.04)), (47, (0.538, 0.308, 10, 1.04)), (49, (0.541, 0.228, 12, 1.05)), (51, (0.545, 0.154, 14, 1.06)),
     (53, (0.548, 0.089, 16, 1.08)), (55, (0.549, 0.035, 19, 1.09)), (58, (0.560, -0.025, 19, 1.09)), (60, (0.570, -0.100, 19, 1.09)), (62, (0.580, -0.180, 19, 1.09))],
    [(0, (0.640, 0.040, -14, 0.97)), (3, (0.645, 0.100, -14, 0.97)), (6, (0.650, 0.245, -14, 0.97)), (9, (0.660, 0.320, -14, 0.97)), (12, (0.690, 0.410, -14, 0.97)), (14, (0.704, 0.456, -14, 0.97)),
     (15, (0.709, 0.471, -11, 0.98)), (16, (0.712, 0.483, -3, 0.99)), (17, (0.715, 0.490, 4, 1.00)), (18, (0.717, 0.492, 10, 0.99)), (19, (0.720, 0.491, 16, 0.99)), (20, (0.722, 0.487, 20, 0.99)),
     (21, (0.724, 0.481, 23, 0.99)), (22, (0.726, 0.473, 25, 0.99)), (23, (0.728, 0.463, 25, 1.00)), (24, (0.730, 0.450, 24, 1.00)), (25, (0.731, 0.436, 22, 1.00)), (26, (0.732, 0.422, 20, 1.00)),
     (27, (0.734, 0.408, 16, 1.00)), (28, (0.735, 0.394, 12, 1.00)), (29, (0.736, 0.401, 14, 1.01)), (30, (0.736, 0.416, 18, 1.01)), (31, (0.738, 0.431, 20, 1.01)), (32, (0.740, 0.447, 23, 1.01)),
     (33, (0.742, 0.460, 24, 1.02)), (34, (0.743, 0.474, 25, 1.02)), (35, (0.743, 0.484, 24, 1.02)), (36, (0.744, 0.493, 22, 1.02)), (37, (0.744, 0.499, 18, 1.02)), (38, (0.744, 0.502, 14, 1.01)),
     (39, (0.744, 0.503, 8, 1.00)), (40, (0.744, 0.499, 2, 1.00)), (41, (0.743, 0.490, -5, 0.99)), (42, (0.742, 0.475, -11, 0.98)), (43, (0.742, 0.456, -16, 0.98)), (44, (0.741, 0.431, -20, 0.97)),
     (46, (0.739, 0.369, -19, 0.97)), (48, (0.739, 0.304, -18, 0.97)), (50, (0.739, 0.241, -16, 0.97)), (52, (0.740, 0.185, -14, 0.98)), (53, (0.740, 0.159, -13, 0.98)), (56, (0.740, 0.090, -13, 0.98)),
     (58, (0.750, 0.045, -13, 0.98)), (60, (0.755, 0.035, -13, 0.98)), (62, (0.750, 0.000, -13, 0.98)), (64, (0.750, -0.030, -13, 0.98)), (66, (0.750, -0.150, -13, 0.98))]]
SC_MAX = 1.1
A3_SIZE = [(.236, .18), (.17, .14), (.175, .15)]     # 悬停段含描边的外接框宽、高（画面比例，f24-f33 实测）：苏最大，州最瘦
FILL = (218, 221, 224)


def _glyph_mask(ch, base=400):
    """超粗斜切块字的白色字面（0/255）：兰亭黑 Heavy 打底，轻微右倾，笔画外扩 3% 字高让笔画几乎挤满字框，
    相邻笔画之间留一道约 3% 字高的黑缝（按「离哪一笔最近」分界），最后把轮廓折成多边形，转角变成斜切硬边。"""
    f = _face([('Lantinghei.ttc', 'Lantinghei SC Heavy'), ('NotoSansCJK*Black*', None), ('NotoSansSC*Black*', None),
               ('Hiragino Sans GB.ttc', 'Hiragino Sans GB W6'), ('PingFang.ttc', 'PingFang SC Semibold'), ('NotoSansCJK*Bold*', None)], base)
    H = base * 2
    im = Image.new('L', (H, H), 0)
    ImageDraw.Draw(im).text((H / 2, H / 2), ch, font=f, fill=255, anchor='mm')
    a = cv2.warpAffine(np.array(im), np.float32([[1, -0.08, 0.08 * H / 2], [0, 1, 0]]), (H, H))
    ink = (a > 127).astype(np.uint8)
    ys, xs = np.nonzero(ink)
    if not len(xs): return np.zeros((H, H), np.uint8), base
    gh = ys.max() - ys.min()
    _, cc = cv2.connectedComponents(ink)
    d, lab = cv2.distanceTransformWithLabels(1 - ink, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP)
    zy, zx = np.nonzero(ink)
    m = np.zeros(lab.max() + 1, np.int32); m[lab[zy, zx]] = cc[zy, zx]
    owner = m[lab]
    seam = ((owner != np.roll(owner, -1, 1)) | (owner != np.roll(owner, -1, 0))).astype(np.uint8)
    seam = cv2.dilate(seam, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(gh * 0.03)) | 1,) * 2))
    white = ((d <= gh * 0.03) & (seam == 0)).astype(np.uint8)
    cs, hier = cv2.findContours(white, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(white)
    eps = gh * 0.012
    for i, c in enumerate(cs):
        if hier[0][i][3] < 0: cv2.fillPoly(out, [cv2.approxPolyDP(c, eps, True)], 1)
    for i, c in enumerate(cs):
        if hier[0][i][3] >= 0: cv2.fillPoly(out, [cv2.approxPolyDP(c, eps, True)], 0)
    return out * 255, gh


def sticker_char(ch, h_px, S, w_px=None):
    """贴纸字（原片 f24 放大对照）：白灰字面 (218,221,224) 占字框约一半，黑描边贴着字形走，右上约 4.5% 字高、
    整体再往左下多偏出 7%（假立体厚度），外轮廓把笔画间的凹口填平、边是折线。整张（含描边）按目标框缩放，宽度优先、高度不超框。"""
    a, gh = _glyph_mask(ch)
    r1, off = int(gh * 0.06), int(gh * 0.065)
    k1 = max(3, 2 * r1 + 1)
    out = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k1, k1)))
    kc = int(gh * 0.16) | 1                          # 笔画之间的凹口一起填黑
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
    shifted = np.roll(np.roll(out, off, axis=0), -off, axis=1)
    sil = np.maximum(out, shifted)
    sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
    cs, _ = cv2.findContours((sil > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    poly = np.zeros_like(sil)
    for c in cs: cv2.fillPoly(poly, [cv2.approxPolyDP(c, gh * 0.01, True)], 255)
    stroke = cv2.GaussianBlur(poly, (0, 0), 1.2)
    fill = cv2.GaussianBlur(a, (0, 0), 0.8)
    rgba = np.zeros(a.shape + (4,), np.uint8)
    rgba[..., 3] = np.maximum(stroke, fill)
    fa = (fill.astype(np.float32) / 255)[..., None]
    rgba[..., :3] = (np.array(FILL, np.float32) * fa).astype(np.uint8)
    img = Image.fromarray(rgba, 'RGBA'); img = img.crop(img.getbbox())
    s_ = h_px / img.height
    if w_px: s_ = min(w_px / img.width, h_px / img.height)
    return img.resize((max(1, int(img.width * s_)), max(1, int(img.height * s_))), Image.LANCZOS)


# ---------- 吊线：每个字头顶一条扁平纸带（审计「吊线专项」表） ----------
RIB_AX = [0.0, -0.15, -0.03]                         # 挂点在字宽方向的位置（0 = 字中心）：苏 50%、州 35%、河 47%
RIB_COL = [(165, 170, 176), (155, 160, 166), (142, 147, 152)]   # 三根亮度不同：苏≈160、州≈150、河≈138
RIB_A = [   # 松弛摆幅（px@1080），按原片帧号：f3-f9 下落起步 S 形、f10-f12 绷直、f46 起飞出越来越松；回弹段（f16-f40）的弯由字的上行速度另算（_slack）
    [(0, 0), (4, 10), (8, 6), (10, 0), (13, 8), (16, 0), (45, 0), (48, 8), (51, 20), (53, 25)],
    [(0, 0), (4, 18), (7, 20), (10, 0), (41, 0), (45, 6), (49, 20), (53, 25)],
    [(0, 0), (7, 10), (9, 0), (46, 0), (47, 12), (49, 7), (51, 30), (53, 30)]]
RIB_LEAN = [[(0, .02), (16, .02), (18, .06)], [(0, .01)], [(0, .02), (16, .02), (18, .06)]]   # 下端比上端偏右：悬停段约 3.5°
RIB_HOOK = [1, 0, -1]                                 # f50 起顶段卷成 J 形钩的方向：苏向右、河向左
# 回弹时线的松紧（原片 f16-f43 逐帧看线）：字往上弹线就松、整根鼓出一道弧（弧顶在上 1/3 处，不是波纹），往下拉线就绷直。
# 弯出现在上行开始后 1-2 帧，原片 f18 苏河、f28 州顶段、f37-f39 苏、f42-f43 州的弯都在 8-15px@1080；这里按「近 4 帧上行速度
# （逐帧衰减 0.7）× 0.6」算弧高，封顶 15px（州上行最快约 26px/帧 → 15px，河约 20 → 12px，苏约 11 → 7px），弧往字正在转的方向鼓，
# 松的时候线的倾斜也收回一半。f41 起淡出，交给 RIB_A 的飞出表。
SLACK_GAIN, SLACK_MAX, SLACK_DECAY = 0.6, 15.0, 0.7


def _ribbon(lay, P, f, i, S, slack=0.0):
    """从画面上边框外垂到挂点 P 的冷浅灰扁纸带：宽 13.5px@1080，翻面处变窄，右侧 2-3px 亮边，4 倍超采样后轻微柔化。
    松弛时整根只弯成一两道大 S（波长 420px@1080，对照 f6、f8、f38 放大图），不是细密的波纹。"""
    if P[1] <= 2: return
    A = interp_track(RIB_A[i], f)
    lean = interp_track(RIB_LEAN[i], f) * (1 - 0.5 * min(1.0, abs(slack) / SLACK_MAX))
    hook = RIB_HOOK[i] * min(1.0, max(0.0, (f - 49) / 2))
    y = np.append(np.arange(-12 * S, P[1], 6 * S), P[1])
    u = np.clip(y / P[1], 0, 1)
    x = P[0] - lean * (P[1] - y) + A * S * np.sin(2 * math.pi * y / (420 * S) + 0.9 * f) * np.sin(math.pi * u)
    x = x + slack * S * np.sin(math.pi * u ** 0.75)    # 回弹松弛：一整道弧
    A = A + abs(slack)
    if hook: x = x + hook * 28 * S * np.clip(1 - u / 0.3, 0, None) ** 2
    amp = 0.15 + 0.35 * min(1.0, A / 10)              # 绷直时几乎不翻面，松弛时一胖一瘦
    wd = 13.5 * S * (1 - amp * (1 - np.abs(np.cos(y / (260 * S) + 0.4 * f))))
    tx, ty = np.gradient(x), np.gradient(y)
    nl = np.hypot(tx, ty) + 1e-6
    nx, ny = ty / nl, -tx / nl                        # 指向右侧的法线
    pad = 30 * S
    x0, y0 = int(max(0, x.min() - pad)), int(max(0, y.min() - pad))
    x1, y1 = int(min(lay.width, x.max() + pad)), int(min(lay.height, P[1] + pad))
    if x1 <= x0 or y1 <= y0: return
    K = 4

    def pts(off):
        return [((xx + nnx * o - x0) * K, (yy + nny * o - y0) * K) for xx, yy, nnx, nny, o in zip(x, y, nx, ny, off)]
    im = Image.new('RGBA', ((x1 - x0) * K, (y1 - y0) * K), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.polygon(pts(-wd / 2) + pts(wd / 2)[::-1], fill=RIB_COL[i] + (235,))
    hl = np.minimum(2.5 * S, wd * 0.3)
    d.polygon(pts(wd / 2 - hl) + pts(wd / 2)[::-1], fill=(208, 212, 216, 255))
    im = im.resize((x1 - x0, y1 - y0), Image.LANCZOS)
    arr = np.array(im)
    rng = np.random.default_rng(int(f * 7 + i))
    g = rng.normal(0, 5, arr.shape[:2])[..., None]    # 压缩噪点级别的碎亮点
    arr[..., :3] = np.clip(arr[..., :3] + g, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr).filter(ImageFilter.GaussianBlur(0.6 * S))
    lay.alpha_composite(im, (x0, y0))


WATER_LABELS = ['pond', 'lake', 'river', 'water', 'sea']
WATER_VOCAB = WATER_LABELS + ['sky', 'sand', 'ground', 'grass', 'rock']   # 只和「一大片」的东西比；树、人、建筑的大框会在去重时把水面框吃掉


def _water_region(frame):
    """开场第一帧里找水面（开放词表检测：水、湖、池塘、河、海，和天空、沙地等一起比，水面这类「一大片」的东西置信度普遍只有
    0.01-0.05，但框很准）：取上沿在画面 35% 以下、置信度最高的一块，框内羽化成蒙版；倒影的镜像线取框高 25% 处（原片 f20 两团倒影反推约 0.68H）。
    返回 (水面蒙版 0-1, 镜像线 y, 倒影中心 y 下限, 上限, 超过就不画的界线)：倒影中心收在框高 25%-75% 之间；没装识别环境、没有水面或水面太窄返回 None（不画倒影）。"""
    import hashlib, json, os
    import perceive
    if not perceive.available(): return None
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (480, int(480 * h / w)), interpolation=cv2.INTER_AREA)
    d = os.path.expanduser('~/.cache/odd-vlog/water'); os.makedirs(d, exist_ok=True)
    key = hashlib.md5(small.tobytes() + ' '.join(WATER_VOCAB).encode()).hexdigest()[:12]
    img, out = os.path.join(d, f'{key}.jpg'), os.path.join(d, f'{key}.json')
    if not os.path.exists(out):
        cv2.imwrite(img, cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        try: perceive.run_jobs([dict(op='detect', images=[img], out=out, vocab=WATER_VOCAB, conf=0.01)], d)
        except Exception: return None
    # 字是贴在镜头前的，只有近处一大片水面（原片池塘占下半画面）才照得出倒影；远处一窄条海面框得不准、会把倒影画到岸上，不画
    objs = [o for o in json.load(open(out)).get(img, []) if o['label'] in WATER_LABELS and o['box'][1] > 0.35
            and (o['box'][2] - o['box'][0]) > 0.5 and (o['box'][3] - o['box'][1]) > 0.22]
    if not objs: return None
    b = max(objs, key=lambda o: o['conf'])['box']
    m = np.zeros((h, w), np.float32)
    m[int(b[1] * h):int(b[3] * h), int(b[0] * w):int(b[2] * w)] = 1
    y25, y75 = (b[1] + 0.25 * (b[3] - b[1])) * h, (b[3] - 0.25 * (b[3] - b[1])) * h
    return cv2.GaussianBlur(m, (0, 0), 12 * w / 1080), y25, y25, y75, (b[3] + 0.05) * h


class StickerTitle(Track):
    """A3：几个汉字各自是一张贴纸（各自大小、倾角），每个字头顶吊着一条纸带，落入 → 落到底弹回一个来回（字像挂在松紧带上，
    边弹边像钟摆一样左右晃，线往上弹时松出弯、往下拉时绷直）→ 再落到底 → 向上错峰飞出（线跟着字一起出画），共 66 帧，不淡入淡出。默认夹在前景（树干、柱子）后面；人像挡住某个字超过 15% 时，
    这个字改到人像前面（原片只让树干整字遮挡，人只挡住凤冠那一小块；换成大号人像时会把字整个吞掉）。开场画面里有水面时，字在水里有模糊倒影（f13-f35）。
    文字：hook.text，默认用模板歌名。"""
    NEEDS = {0: {'fg': {'labels': ['tree trunk', 'pillar', 'person']}, 'people': {'labels': ['person']}}}

    def __init__(self, spec, env):
        super().__init__(spec, env)
        txt = spec.get('text') or song_parts(env['tpl'], env['plan'])[0]
        chars = [c for c in txt if not c.isspace()][:5] or ['苏', '州', '河']
        n = len(chars)
        self.items = []
        for i, ch in enumerate(chars):
            u = 1.0 if n == 1 else i * 2 / (n - 1)            # 映射到原片 3 个字的轨道之间
            a, b = int(min(1, u)), int(min(2, math.ceil(u)))
            mix = u - a
            sz = tuple(A3_SIZE[a][j] * (1 - mix) + A3_SIZE[b][j] * mix for j in range(2))
            if n > 3: sz = (sz[0] * 3 / n, sz[1] * 3 / n)
            img = sticker_char(ch, sz[1] * self.h * SC_MAX, self.S, sz[0] * self.w * SC_MAX)    # 按最大缩放画，逐帧往下缩
            ax = RIB_AX[a] * (1 - mix) + RIB_AX[b] * mix
            self.items.append((img, a, b, mix, ax, a if mix < 0.5 else b))
        self.behind = spec.get('behind', True)
        self.water = None
        self.front = set()

    def slot_ready(self, ctx, rel):
        if rel == 0 and self.spec.get('reflection', True):
            self.water = _water_region(ctx.frames[0])

    def _pose(self, f):
        out = []
        for big, a, b, mix, ax, ri in self.items:
            pa, pb = interp_track(A3_KEYS[a], f), interp_track(A3_KEYS[b], f)
            x, y, ang, sc = (pa[j] * (1 - mix) + pb[j] * mix for j in range(4))
            sc /= SC_MAX
            img = big if sc > 0.995 else big.resize((max(1, round(big.width * sc)), max(1, round(big.height * sc))), Image.LANCZOS)
            cx, cy = x * self.w, y * self.h
            r = math.radians(ang)
            vx, vy = ax * img.width, -0.4 * img.height                   # 挂点：字顶往里收 10% 字高，线头藏在黑描边后面
            P = (cx + vx * math.cos(r) - vy * math.sin(r), cy + vx * math.sin(r) + vy * math.cos(r))
            out.append((img, (cx, cy), ang, P, ri, self._slack(a, b, mix, f)))
        return out

    def _slack(self, a, b, mix, f):
        """回弹段线的松弛摆幅（px@1080）：近 4 帧里字往上走的速度，逐帧衰减取最大；f41 起淡出交给飞出表。"""
        w = min(1.0, max(0.0, (47 - f) / 6))
        if w <= 0 or f < 14: return 0.0
        y = lambda t: (interp_track(A3_KEYS[a], t)[1] * (1 - mix) + interp_track(A3_KEYS[b], t)[1] * mix) * self.h / self.S
        up = max(max(0.0, y(f - j - 1) - y(f - j)) * SLACK_DECAY ** j for j in range(4))
        r = lambda t: interp_track(A3_KEYS[a], t)[2] * (1 - mix) + interp_track(A3_KEYS[b], t)[2] * mix
        return w * min(SLACK_MAX, SLACK_GAIN * up) * (1 if r(f) >= r(f - 3) else -1)

    def _occluders(self, ctx, rel, k):
        """(只挡整字的前景：树干柱子, 人像)。转场把底图换成别的画面时，这一镜自己的前景蒙版对不上，只认贴进来的人像。"""
        replaced = k in getattr(ctx, 'bg_replaced', ())
        hard = people = None
        if not replaced:
            fg = ctx.mask('fg', k, feather=1.2 * self.S)
            pp = ctx.mask('people', k, feather=1.2 * self.S) if rel == 0 else None
            people = pp
            if fg is not None: hard = fg if pp is None else np.clip(fg - pp, 0, 1)
        ex = ctx.fg_extra.get(k)
        if ex is not None and not np.isscalar(ex): people = ex if people is None else np.maximum(people, ex)
        return hard, people

    def _reflect(self, size, poses):
        """水面倒影（f13-f35，审计 P1）：字上下翻转、黑描边提亮成浅灰、55% 不透明、模糊 8px，按「水面线 + (水面线 − 字中心)×0.8」摆位，只留在水面里。"""
        wm, wl, lo, hi, bot = self.water
        out = Image.new('RGBA', size, (0, 0, 0, 0))
        for img, (cx, cy), ang, P, ri, sl in poses:
            ry = wl + (wl - cy) * 0.8
            if ry > bot: continue                                       # 镜像位置已经落到水面外（岸上）：这个字没有倒影
            ry = lo + (hi - lo) * (1 - math.exp(-max(0.0, ry - lo) / (hi - lo)))   # 窄水面（海边一条）时柔和地收在水面中段
            if cy > wl: continue
            arr = np.array(img.transpose(Image.FLIP_TOP_BOTTOM)).astype(np.float32)
            arr[..., :3] = 170 + arr[..., :3] * (60 / 255)   # 黑描边和字缝提亮成浅灰，字面接近白：一团白里隐约有倒着的笔画
            arr[..., 3] *= 0.55
            paste(out, Image.fromarray(arr.astype(np.uint8)), (cx, ry), -ang, sy=0.8)
        out = out.filter(ImageFilter.GaussianBlur(8 * self.S))
        a = np.array(out)
        a[..., 3] = (a[..., 3] * wm).astype(np.uint8)
        return Image.fromarray(a)

    def draw(self, ctx, rel, k, t, top, behind):
        f = self.f_of(t)
        if f > 65: return
        poses = self._pose(f)
        if not self.behind:
            for img, c, ang, P, ri, sl in poses: _ribbon(top, P, f, ri, self.S, sl)
            for img, c, ang, P, ri, sl in poses: paste(top, img, c, ang)
            return
        hard, people = self._occluders(ctx, rel, k)
        both = hard if people is None else (people if hard is None else np.maximum(hard, people))

        def put(layer, occ):
            if occ is not None:
                arr = np.array(layer)
                arr[..., 3] = (arr[..., 3] * (1 - occ)).astype(np.uint8)
                layer = Image.fromarray(arr)
            top.alpha_composite(layer)
        if self.water is not None and f < 40 and (rel == 0 or k in getattr(ctx, 'bg_replaced', ())):
            put(self._reflect(top.size, poses), both)
        rib, rib_f = Image.new('RGBA', top.size, (0, 0, 0, 0)), Image.new('RGBA', top.size, (0, 0, 0, 0))
        for j, (img, c, ang, P, ri, sl) in enumerate(poses): _ribbon(rib_f if j in self.front else rib, P, f, ri, self.S, sl)
        put(rib, both)
        put(rib_f, hard)                                  # 字改到人像前面时，它的线也跟着到人前面（不然线在人头后断掉、字却浮在前面）
        for j, (img, c, ang, P, ri, sl) in enumerate(poses):
            lay = Image.new('RGBA', top.size, (0, 0, 0, 0))
            paste(lay, img, c, ang)
            if people is not None and j not in self.front:
                al = np.array(lay.split()[3], np.float32) / 255
                if float((al * people).sum() / max(1.0, al.sum())) > 0.15: self.front.add(j)
            put(lay, hard if j in self.front else both)       # 人像挡住超过 15% 的字从此一直在人前面（不来回闪），只让树干柱子挡


# ======================================================================
# A11 苏州河：「正在播放」小组件从挥动的手掌上弹出，跨切点落到下一镜的物体上，跟着走、跟着转，越转越小，从右边框飞走
# ======================================================================

def now_playing_widget(w, cover=None, line1='', line2=''):
    """iOS「正在播放」方形小组件（原片 f89 放大对照）：浅灰磨砂底 (146,148,157)，上沿亮约 8、下沿暗约 4（f89 实测上 (155,156,165)、中 (140,143,155)），圆角 0.20；
    左上封面 0.345 见方；右上 AirPlay 圆钮（中心 0.78,0.22，直径 0.28，底色深一档，白色同心弧+三角）；
    两行左对齐字（x=0.09，行中心 y=0.545 / 0.655，字高 0.06，第 1 行半粗白、第 2 行白 55%，超宽右侧硬截断）；
    底部 ⏪ ⏸ ⏩（y=0.845，⏸ 高 0.15，左右是双三角）。"""
    K = 3
    W_ = w * K
    im = Image.new('RGBA', (W_, W_), (0, 0, 0, 0))
    rad = W_ * 0.20
    grad = np.linspace(8, -4, W_, dtype=np.float32)[:, None, None]
    rng = np.random.default_rng(3)
    grain = cv2.GaussianBlur(rng.normal(0, 3, (W_, W_)).astype(np.float32), (0, 0), K)[..., None]
    base = np.clip(np.array((146, 148, 157), np.float32)[None, None] + grad + grain, 0, 255).astype(np.uint8)
    mask = Image.new('L', (W_, W_), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, W_ - 1, W_ - 1], radius=rad, fill=255)
    im.paste(Image.fromarray(base, 'RGB').convert('RGBA'), (0, 0), mask)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, W_ - 1, W_ - 1], radius=rad, outline=(120, 122, 128, 120), width=max(1, K))
    m0, cs = W_ * 0.082, W_ * 0.345
    if cover is not None:
        c = Image.fromarray(cv2.resize(cover, (int(cs), int(cs)), interpolation=cv2.INTER_AREA)).convert('RGBA')
        mk = Image.new('L', c.size, 0); ImageDraw.Draw(mk).rounded_rectangle([0, 0, c.width - 1, c.height - 1], radius=cs * 0.2, fill=255)
        im.paste(c, (int(m0), int(W_ * 0.088)), mk)
    # AirPlay 圆钮
    ax, ay, ar = W_ * 0.78, W_ * 0.22, W_ * 0.14
    d.ellipse([ax - ar, ay - ar, ax + ar, ay + ar], fill=(140, 142, 148, 255))
    lw = max(1, int(W_ * 0.009))
    for rr in (W_ * 0.052, W_ * 0.033):
        d.arc([ax - rr, ay - rr - W_ * 0.004, ax + rr, ay + rr - W_ * 0.004], 140, 400, fill=(255, 255, 255, 255), width=lw)
    d.ellipse([ax - W_ * 0.012, ay - W_ * 0.016, ax + W_ * 0.012, ay + W_ * 0.008], fill=(255, 255, 255, 255))
    d.polygon([(ax, ay + W_ * 0.012), (ax - W_ * 0.036, ay + W_ * 0.056), (ax + W_ * 0.036, ay + W_ * 0.056)], fill=(255, 255, 255, 255))
    # 两行字：右侧 0.90 处硬截断
    tx, clip = W_ * 0.09, W_ * 0.90
    txt = Image.new('RGBA', (W_, W_), (0, 0, 0, 0)); td = ImageDraw.Draw(txt)
    f1 = _face([('PingFang.ttc', 'PingFang SC Semibold'), ('NotoSansCJK*-Bold*', None), ('NotoSansSC*', None)], W_ * 0.07)
    f2 = _face([('PingFang.ttc', 'PingFang SC Regular'), ('NotoSansCJK*-Regular*', None), ('NotoSansSC*', None)], W_ * 0.07)
    td.text((tx, W_ * 0.545), line1, font=f1, fill=(255, 255, 255, 245), anchor='lm')
    td.text((tx, W_ * 0.655), line2, font=f2, fill=(255, 255, 255, 140), anchor='lm')
    ta = np.array(txt); ta[:, int(clip):, 3] = 0
    im.alpha_composite(Image.fromarray(ta))
    # 控制键
    by, s = W_ * 0.845, W_ * 0.075
    for dx in (-s * 0.58, s * 0.58):
        d.rounded_rectangle([W_ * 0.5 + dx - s * 0.3, by - s, W_ * 0.5 + dx + s * 0.3, by + s], radius=s * 0.12, fill=(255, 255, 255, 255))
    tw, th = W_ * 0.072, W_ * 0.046
    for cx, sg in ((W_ * 0.215, -1), (W_ * 0.785, 1)):
        for j in (-0.5, 0.5):
            x0 = cx + j * tw * sg
            d.polygon([(x0 - tw / 2 * sg, by - th), (x0 - tw / 2 * sg, by + th), (x0 + tw / 2 * sg, by)], fill=(255, 255, 255, 255))
    return im.resize((w, w), Image.LANCZOS)


# 弹出（原片帧号）：宽度（画面宽比例）和从手掌到落点的进度；落点 (0.49W, 0.565H)
NP_WIDTH = [(78, .028), (79, .035), (80, .045), (81, .06), (82, .08), (83, .11), (84, .14), (85, .17), (86, .19), (87, .215), (88, .235), (89, .245)]
NP_GO = [(78, 0), (80, .13), (82, .35), (84, .57), (86, .76), (88, .92), (89, 1)]
NP_LAND = (.49, .565)
# 切点后（f90 起）跟着叶子走：中心、倾角（顺时针）、宽度，f90-f119 逐帧量
NP_FLY = [(90, (.47, .567, 0, .245)), (93, (.48, .60, 8, .235)), (96, (.56, .60, 15, .23)), (99, (.61, .53, 20, .21)),
          (102, (.67, .42, 28, .20)), (104, (.73, .37, 30, .185)), (107, (.86, .34, 45, .16)), (110, (.91, .40, 75, .125)),
          (113, (.94, .48, 90, .10)), (117, (.89, .57, 120, .09)), (118, (.83, .59, 130, .085)), (119, (.77, .62, 140, .08))]
NP_MAX = 0.245


def _dir_blur(img, vx, vy, n=5):
    """沿运动方向的 5 层叠加模糊（叶子快速甩动时 f102-f107 那样）。"""
    big = Image.new('RGBA', (img.width + 2 * int(abs(vx)) + 4, img.height + 2 * int(abs(vy)) + 4), (0, 0, 0, 0))
    acc = np.zeros((big.height, big.width, 4), np.float32)
    ox, oy = (big.width - img.width) // 2, (big.height - img.height) // 2
    src = np.array(img).astype(np.float32)
    for j in range(n):
        u = j / (n - 1) - 0.5
        x, y = int(round(ox + u * vx)), int(round(oy + u * vy))
        acc[y:y + img.height, x:x + img.width] += src
    return Image.fromarray((acc / n).astype(np.uint8))


class NowPlayingWidget(Track):
    DETECT = {0: ['hand', 'person', 'statue'], 1: ['leaf', 'flower', 'cup', 'bottle', 'phone', 'book', 'hand']}
    ORIGIN = 78                      # 轨道 t0 = 原片 f78（小组件第一次出现）

    def __init__(self, spec, env):
        super().__init__(spec, env)
        title, artist = song_parts(env['tpl'], env['plan'])
        self.lines = (spec.get('line1') or title, spec.get('line2') or artist)
        self.cover = env.get('cover')
        self.img = now_playing_widget(int(NP_MAX * self.w), self.cover, *self.lines)
        self.state = {}

    @staticmethod
    def _cover_score(img):
        """封面在小组件里只有约 90px 见方：够亮、明暗反差和颜色够，缩小了才看得出是张图，暗灰的地面缩小了就是一块灰板。"""
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        sat = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32)
        return float(g.std() + 0.4 * sat.mean() - 1.5 * max(0.0, 70 - g.mean()))

    def _pick_cover(self, ctx, bodies):
        """封面候选：编排给的（下一镜首帧）、这一镜里人或雕像的上半身（像原片的歌手头像）、这一镜画面中间；挑缩小后最看得清的。"""
        f0 = ctx.frames[0]; H_, W_ = f0.shape[:2]
        cands = [] if self.cover is None else [('下一镜首帧', self.cover)]
        for b in bodies:
            x0, y0, x1, y1 = b[0] * W_, b[1] * H_, b[2] * W_, b[3] * H_
            side = min(x1 - x0, 0.5 * (y1 - y0))
            if side < 0.12 * W_: continue
            cx, cy = (x0 + x1) / 2, y0 + 0.5 * side
            xa, ya = int(np.clip(cx - side / 2, 0, W_ - side)), int(np.clip(cy - side / 2, 0, H_ - side))
            cands.append(('主体上半身', f0[ya:ya + int(side), xa:xa + int(side)]))
        side = W_ // 2
        cands.append(('画面中间', f0[(H_ - side) // 2:(H_ + side) // 2, (W_ - side) // 2:(W_ + side) // 2]))
        name, best = max(cands, key=lambda c: self._cover_score(c[1]))
        if best is not self.cover:
            self.img = now_playing_widget(int(NP_MAX * self.w), np.ascontiguousarray(best), *self.lines)
        return name

    def _land(self, born, hand, bodies):
        """落点：原片落在挥手那只手旁边的空处 (0.49W, 0.565H)。换成用户素材后不能落在人或雕像的身体中段（胸口到胯部）上：
        在画面里撒候选点，压到身体中段重罚、压到人身上轻罚、离手（没有手就离原片落点）越远越罚，挑最小的。"""
        half = 0.5 * NP_MAX * self.w
        pref = np.array(born if hand else (NP_LAND[0] * self.w, NP_LAND[1] * self.h))
        mids = [(b[0] * self.w, (b[1] + 0.3 * (b[3] - b[1])) * self.h, b[2] * self.w, (b[1] + 0.8 * (b[3] - b[1])) * self.h) for b in bodies]
        whole = [(b[0] * self.w, b[1] * self.h, b[2] * self.w, b[3] * self.h) for b in bodies]
        hb = [] if not hand else [tuple(v * (self.w if i % 2 == 0 else self.h) for i, v in enumerate(hand['box']))]
        def ov(x, y, boxes):
            return sum(max(0.0, min(x + half, b[2]) - max(x - half, b[0])) * max(0.0, min(y + half, b[3]) - max(y - half, b[1])) for b in boxes) / (4 * half * half)
        best = None
        for x in np.linspace(half + 0.03 * self.w, self.w - half - 0.03 * self.w, 15):
            for y in np.linspace(half + 0.06 * self.h, self.h - half - 0.12 * self.h, 17):
                c = 10 * ov(x, y, mids) + ov(x, y, whole) + 0.5 * ov(x, y, hb) + 2.5 * math.dist((x, y), pref) / self.w
                if best is None or c < best[0]: best = (c, (float(x), float(y)))
        return best[1]

    def slot_ready(self, ctx, rel):
        st = self.state
        if rel == 0:
            objs = self.found.get(0) or []
            hand = next((o for o in objs if o['label'] == 'hand'), None)
            person = next((o for o in objs if o['label'] in ('person', 'statue')), None)
            bodies = [o['box'] for o in objs if o['label'] in ('person', 'statue')]
            if hand:                                       # 手掌：手框中心再往上 0.25 个手框高
                b = hand['box']; st['born'] = ((b[0] + b[2]) / 2 * self.w, ((b[1] + b[3]) / 2 - 0.25 * (b[3] - b[1])) * self.h)
            elif person: st['born'] = ((person['box'][0] + person['box'][2]) / 2 * self.w, (person['box'][1] + (person['box'][3] - person['box'][1]) * 0.3) * self.h)
            else: st['born'] = (0.63 * self.w, 0.43 * self.h)
            st['land'] = self._land(st['born'], hand, bodies)
            cv = self._pick_cover(ctx, bodies)
            print(f"包装 A11 正在播放小组件：从{'手边' if hand else '人身上' if person else '画面中部'}弹出，"
                  f"落在 ({st['land'][0] / self.w:.2f}, {st['land'][1] / self.h:.2f})（避开人和雕像身体中段）；封面用{cv}", flush=True)
        elif rel == 1:
            st['quads'] = None
            obj = (self.found.get(1) or [None])[0]
            if obj:
                c = _box_center(obj['box'], self.w, self.h)
                q = 0.05 * self.w
                quads = layers.plane_track(ctx.frames, [(c[0] - q, c[1] - q), (c[0] + q, c[1] - q), (c[0] + q, c[1] + q), (c[0] - q, c[1] + q)], 0)
                cs = np.array([np.mean(qd, axis=0) for qd in quads])
                if np.max(np.linalg.norm(cs - cs[0], axis=1)) >= 0.05 * self.w: st['quads'] = quads   # 物体真的在动才跟它，不然用原片轨迹
            st['prev'] = None

    def _put(self, top, p, ang, wf):
        st = self.state
        s = wf / (NP_MAX * self.w)
        img = self.img.resize((max(1, int(self.img.width * s)), max(1, int(self.img.height * s))), Image.LANCZOS)
        pv = st.get('prev')
        if pv is not None:
            v = np.array(p) - np.array(pv)
            if np.hypot(*v) > 45 * self.S: img = _dir_blur(img, v[0] * 0.5, v[1] * 0.5)
        st['prev'] = p
        paste(top, img, p, ang)

    def draw(self, ctx, rel, k, t, top, behind):
        st = self.state; f = self.f_of(t)
        if rel == 0:
            bx, by = st['born']
            g = interp_track(NP_GO, f)
            land = st.get('land', (NP_LAND[0] * self.w, NP_LAND[1] * self.h))
            p = (bx + (land[0] - bx) * g, by + (land[1] - by) * g)
            st['last'] = p
            self._put(top, p, 0, interp_track(NP_WIDTH, f) * self.w)
        elif rel == 1:
            x, y, ang, wf = interp_track(NP_FLY, f)
            p = np.array((x * self.w, y * self.h))
            if 'last' in st: p = p + (np.array(st['last']) - np.array((NP_FLY[0][1][0] * self.w, NP_FLY[0][1][1] * self.h)))
            qs = st.get('quads')
            if qs:                                         # 物体真的在动：切点后前 6 帧粘着它走、跟着它转，之后叠上原片的飞走轨迹
                qd, q0 = qs[min(k, 5, len(qs) - 1)], qs[0]
                p = p + (np.mean(qd, axis=0) - np.mean(q0, axis=0))
                ang += math.degrees(math.atan2(qd[1][1] - qd[0][1], qd[1][0] - qd[0][0])) - math.degrees(math.atan2(q0[1][1] - q0[0][1], q0[1][0] - q0[0][0]))
            self._put(top, tuple(p), ang, wf * self.w)

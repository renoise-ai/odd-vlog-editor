"""物体配包装：贴在真实平面上的包装（手法库 D8 地面、D9 手持叶子/卡片）。

D8 地面（一年秋 镜 1、镜 16；富士山下 镜 6），spec.mode 选做法，不写时按模板条目的 target/note 判断：
  lyric   歌词印在地面标线上：在画面里找刷漆标线（斑马线、车道线、球场直线），歌词按透视印在标线中间，正片叠底让漆面纹理透出来，
          跟着地面平面跟踪；人和动物走过时字被腿挡住（夹在前景后面）。唱到哪个字才印出哪个字。优先选人脚下、要踩过去的那条线。
  emoji   emoji 贴地跟踪：放进地上的白漆圈里，没有圈就放在主体脚边的空地上，跟着地面平移和滚转。
  sticker 模切贴纸当落叶：一张躺在地上，第二张从右边翻飞飘落，两张都贴地跟踪。
D9 手持叶子、卡片（一年秋 镜 21-22；苏州河 镜 4），spec.mode 选做法：
  glow    发光歌词字：找手里拿着的一块面（叶子 → 卡片纸张票 → 书、手机 → 杯身、碗），抠出来逐帧跟踪，
          字像阳光透过镂空字打在面上（原底色提亮 + 暖光），沿长轴竖排两列，严格裁在轮廓里，唱到才亮。
  widget  「正在播放」小组件落在上面，跟着它走、跟着它转。
找不到合适的面就不画，日志里说明原因。参数实测见 逐帧记录/a5_fuji.md 3.7、a3_autumn.md 第 5 节，按画宽和物体尺寸归一化。
"""
import json, math, os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from common import FPS, find_font, song_path
import props
import overlays as ov
import layers
from openers.base import Track, ease_out, ease_in_out, paste
from openers.autumn import orange_img, _ground_anchor, ORANGE_H
from layers import detect_frames as _detect, segment_frames as _segment
from props import soft_rgba as _soft
from openers.suzhou import now_playing_widget, _dir_blur, NP_MAX
from openers.base import song_parts

PUNCT = set('，。、！？,.!?…—-·．：:；;「」『』“”"\'（）() ')


def _log(eid, msg): print(f"包装 {eid} {NAMES[eid]}：{msg}", flush=True)


def _ttc(pat, name, size):
    """ttc 字体按全名挑字重，找不到退回第一个字重。"""
    p = find_font(pat)
    for i in range(16):
        try: f = ImageFont.truetype(p, int(size), index=i)
        except OSError: break
        if ' '.join(f.getname()) == name: return f
    return ImageFont.truetype(p, int(size))


def _mode(spec, table, default):
    if spec.get('mode'): return spec['mode']
    s = (spec.get('target') or '') + (spec.get('note') or '')
    for kw, m in table:
        if kw in s: return m
    return default


def _krange(ctx, t0, t1):
    k0 = int(np.clip(round((t0 - ctx.s['t0']) * FPS), 0, ctx.n - 1))
    k1 = int(np.clip(round((t1 - ctx.s['t0']) * FPS), k0 + 1, ctx.n))
    return k0, k1


def _track_quad(frames, quad, k0, k1):
    """一块平面从第 k0 帧向前、向后各跟一次，返回 0..k1-1 每帧四个角。"""
    fr = frames[:k1]
    fwd = layers.plane_track(fr, quad, k0)
    if k0 == 0: return fwd
    bwd = layers.plane_track(fr[::-1], quad, len(fr) - 1 - k0)[::-1]
    return bwd[:k0] + fwd[k0:]


def _small(frames):
    return [cv2.resize(f, (layers.MW, layers.MH), interpolation=cv2.INTER_AREA) for f in frames]


# ---------- 歌词逐字时间 ----------

def lyric_lines(tpl):
    """整句文字取加载后的 lyrics（核对过），每个字的出现时间取 lyrics_words.json（Whisper 逐字时间，字会错、时间可信）。
    一句的时间窗 = 句子区间向前 0.8 秒、向后 0.6 秒，且不越过和相邻句的中点；转写到的字数和整句字数对不上时按位置比例插值。
    返回 [(句起, 句止, [(字, 出现时间), ...])]。"""
    lines = tpl.get('lyrics') or []
    p = song_path(tpl.get('id', ''), 'lyrics_words.json')
    ons = []
    if os.path.exists(p):
        for a, b, wd in json.load(open(p)).get('words', []):
            cs = [c for c in wd if c not in PUNCT]
            ons += [a + (b - a) * i / len(cs) for i in range(len(cs))]
    ons = np.array(sorted(ons))
    disp = tpl.get('lyrics_display') or []          # 画面上印的字（原片是繁体就写繁体），和 lyrics 逐句逐字对应
    out = []
    for i, (a, b, txt) in enumerate(lines):
        chars = [c for c in txt if c not in PUNCT]
        if i < len(disp):
            dc = [c for c in disp[i] if c not in PUNCT]
            if len(dc) == len(chars): chars = dc
        if not chars: continue
        lo = max(a - 0.8, (lines[i - 1][1] + a) / 2) if i else a - 0.8
        hi = min(b + 0.6, (b + lines[i + 1][0]) / 2) if i + 1 < len(lines) else b + 0.6
        o = ons[(ons >= lo) & (ons < hi)] if len(ons) else ons
        if len(o) == 0: o = np.linspace(a, b, len(chars), endpoint=False)
        idx = np.linspace(0, len(o) - 1, len(chars)) if len(chars) > 1 else np.zeros(1)
        out.append((a, b, list(zip(chars, np.interp(idx, np.arange(len(o)), o).tolist()))))
    return out


def lines_for(env, spec, t0, t1, n=2):
    """这段包装要印的歌词：正在唱（或 2.5 秒内刚唱完）的那句，加上后面在 t1 前开唱的句子，最多 n 句。spec.text 可直接给字（t0 时全部出现）。"""
    if spec.get('text'):
        return [[(c, t0) for c in spec['text'] if c not in PUNCT]]
    cand = [cs for a, b, cs in lyric_lines(env['tpl']) if cs[0][1] < t1 and cs[-1][1] > t0 - 2.5]
    cur = [i for i, cs in enumerate(cand) if cs[0][1] <= t0 + 0.3 * (t1 - t0)]
    return cand[cur[-1] if cur else 0:][:n]


def _reveal(t, on):
    """字的出现：唱到那一刻起 2 帧内显出来（原片地面字和叶面字都没有入场动画，这里只做最短的显出）。"""
    return float(np.clip((t - on) * FPS / 2 + 0.5, 0, 1))


# ======================================================================
# D8 地面
# ======================================================================
INK = np.array((30, 30, 25), np.float32)       # 地面字颜色，正片叠底（富士山下 3.7）
CHAR_W = 0.074                                  # 近处一行字宽 80px/1080
CHAR_OF_STRIPE = 0.32                           # 字高 / 标线宽（原片近处黄线宽约 0.22W，字 0.07W）
CHAR_MIN = 0.065                                # 字高下限 / 画宽（原片近处 0.074、远处 0.069）
LYRIC_Y_MAX = 0.72                              # 标线中心最低到画面 72%，再往下会进底部水印区、被画面底边裁掉
STICKER_W = 0.20                                # 模切贴纸宽 / 画宽（一年秋 镜 16）
STICKER_AT = ((0.26, 0.70, -8.0), (0.33, 0.36, 12.0))   # 两张贴纸落定位置（地面区域内比例）和角度：f421 起躺着那张、f431 落定那张
FLUTTER_IN, FLUTTER_N = 4, 6                    # 第二张 f425 从右边飞入，6 帧落定


def _stripes(frame, w, h):
    """刷漆标线：黄漆、白漆分开找连通块，留下条形的（长 ≥ 0.3 画宽、长宽比 ≥ 2.2、填满外接矩形 60% 以上、倾斜 ≤ 40°）。"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    Hh, Ss, Vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    ks = max(3, int(0.006 * w)) | 1
    out = []
    # 亮度门限跟着画面走（整片压过曝光，白漆不一定 >175）：白漆取亮度前 25%，黄漆取亮度过中位数
    vw, vy = max(110.0, float(np.percentile(Vv, 75))), max(90.0, float(np.percentile(Vv, 50)))
    # 拍摄时压暗了曝光、或逆光下的平视路面：磨旧的白漆只有 70-110，低于上面的门限。再按路面自己分一次：
    # 画面下 70% 里低饱和像素（柏油 + 白漆）的 Otsu 门限，且至少比柏油中位亮 20、不低于 40（富士山下整片压暗后白漆只有 50-90）；
    # 这一遍找到的条要比紧挨着的路面亮 1.5 倍以上、四周是不饱和的灰路面，并且至少两条大致平行（斑马线）；
    # 栏杆、墙沿、台阶边这类单根亮边过不了（单根车道线只认第一遍的亮漆）
    low = Vv[int(0.3 * h):][Ss[int(0.3 * h):] <= 50]
    passes = [('白线', (Ss <= 50) & (Vv >= vw), 0.0)]
    if low.size > 0.05 * Vv.size:
        ot, _ = cv2.threshold(low.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        vd = max(float(ot), float(np.median(low)) + 20, 40.0)
        if vd < vw - 5: passes.append(('白线', (Ss <= 50) & (Vv >= vd), 1.5))
    for kind, m, contrast in [('黄线', (Hh >= 14) & (Hh <= 38) & (Ss >= 60) & (Vv >= vy), 0.0)] + passes:
        m = m.astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((ks, ks), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((2 * ks + 1, 2 * ks + 1), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < 0.004 * m.size: continue
            cm = (lab == i).astype(np.uint8)
            cs, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            (cx, cy), (rw, rh), _ = cv2.minAreaRect(max(cs, key=cv2.contourArea))
            L, S_ = max(rw, rh), min(rw, rh)
            if cy < 0.25 * h or L < 0.3 * w or L < 2.2 * S_ or st[i, cv2.CC_STAT_AREA] < 0.6 * rw * rh: continue
            if any(np.hypot(cx - o['c'][0], cy - o['c'][1]) < 0.5 * o['S'] for o in out): continue      # 两遍找到同一条
            if contrast:
                ring = cv2.dilate(cm, np.ones((2 * ks + 1, 2 * ks + 1), np.uint8)) - cm
                if float(np.median(Vv[cm > 0])) < contrast * float(np.median(Vv[ring > 0])) or np.median(Ss[ring > 0]) > 45: continue
            # 标线按外接矩形取四个角：标线本身是长条，四边形逼近在被画面切掉、被人挡住的一端会拉出假透视（字一头大一头小）；
            # 真实的透视变化交给后面的平面跟踪
            q = _long_top(cv2.boxPoints(cv2.minAreaRect(max(cs, key=cv2.contourArea))))
            ang = math.degrees(math.atan2(q[1][1] - q[0][1], q[1][0] - q[0][0]))
            if abs(ang) > 40: continue
            Lq = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
            Sq = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
            out.append(dict(kind=kind, quad=q, c=(cx, cy), L=Lq, S=Sq, ang=ang, dim=bool(contrast)))
    return [s for s in out if not s['dim'] or any(o is not s and o['kind'] == '白线' and abs(o['ang'] - s['ang']) < 12
                                                 and abs(o['c'][1] - s['c'][1]) > 0.8 * max(o['S'], s['S']) for o in out)]


def _long_top(q):
    """四个角按「上边 = 靠上的那条长边，从左到右」重排成 左上、右上、右下、左下（字沿长边印）。"""
    q = np.float32(q)
    e = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    if e[1] + e[3] > e[0] + e[2]: q = np.roll(q, -1, axis=0)        # 让 0-1、2-3 是两条长边
    if (q[2][1] + q[3][1]) < (q[0][1] + q[1][1]): q = np.roll(q, -2, axis=0)
    if q[0][0] > q[1][0]: q = q[[1, 0, 3, 2]]
    return q


def _unit_H(q):
    return cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), np.float32(q))


def _feet(fg, k0, k1):
    """前景（人、动物）每隔 3 帧的脚底点：每块大前景取最低 5% 的像素中心。fg(k) 返回第 k 帧前景蒙版（0-1，和帧同尺寸）或 None。"""
    pts = []
    for k in range(k0, k1, 3):
        m = fg(k)
        if m is None: return pts
        b = (m > 0.5).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < 0.002 * b.size: continue
            ys, xs = np.nonzero(lab == i)
            low = ys >= ys.max() - 0.05 * (ys.max() - ys.min() + 1)
            pts.append((float(xs[low].mean()), float(ys.max())))
    return pts


def lyric_place(frame, lines, feet=()):
    """歌词印在哪几条标线上（渲染和编排复核共用）：找标线 → 按离画面中部、离脚底的远近排序 → 第一句印在最合适的一条，
    后面的句子印在更远的平行标线上（没有就印在第一句上方的同一片路面）。字高不到 0.03 画宽的标线不用。
    返回 (placed, why, 失败原因)：placed 每项 dict(stripe, chars, c 字高像素, rect 标线单位方块里的 u0 v0 u1 v1)；印不上时 placed 为空。"""
    h, w = frame.shape[:2]
    cands = _stripes(frame, w, h)
    if not cands: return [], [], '画面里没找到刷漆标线（斑马线、车道线、球场直线）'
    cands = [s for s in cands if 0.25 * h <= s['c'][1] <= LYRIC_Y_MAX * h] or cands     # 底部是水印区，字别印到那里

    def score(s):
        sc = 0.4 * s['L'] / w - abs(s['c'][1] / h - 0.5)
        if feet:
            d = min(-cv2.pointPolygonTest(s['quad'].reshape(-1, 1, 2), p, True) for p in feet)
            sc += 1.5 * float(np.clip(1 - max(0.0, d) / (0.25 * h), 0, 1))
        return sc
    cands.sort(key=score, reverse=True)
    placed, used, why = [], [], []
    for li, cs in enumerate(lines):
        pool = [s for s in cands if not any(s is u for u in used)]
        if li and placed:       # 后一句印在更远（更靠上）的一条、大致平行的标线上
            ref = placed[0]['stripe']
            pool = [s for s in pool if s['c'][1] < ref['c'][1] - 0.5 * ref['S'] and abs(s['ang'] - ref['ang']) < 15]
            pool.sort(key=lambda s: -s['c'][1])
        for s in pool:
            n = len(cs)
            # 字高取标线宽 0.32（原片比例），标线窄时不小于 0.065 画宽，字溢出标线的部分照样叠印在路面上
            c = min(CHAR_W * w, max(CHAR_OF_STRIPE * s['S'], CHAR_MIN * w), 0.88 * s['L'] / (1.04 * n))
            if c < 0.03 * w: continue
            fu, fv = 1.04 * n * c / s['L'], c / s['S']
            uc = 0.5
            if feet:            # 字放在脚要踩过的地方：脚底点投到标线长轴上
                Hi = np.linalg.inv(_unit_H(s['quad']))
                us = [cv2.perspectiveTransform(np.float32([[p]]), Hi)[0, 0] for p in feet]
                near = [u[0] for u in us if -0.6 < u[1] < 1.6]
                if near: uc = float(np.median(near))
            uc = float(np.clip(uc, fu / 2 + 0.03, 1 - fu / 2 - 0.03))
            placed.append(dict(stripe=s, chars=cs, c=c, rect=(uc - fu / 2, 0.5 - fv / 2, uc + fu / 2, 0.5 + fv / 2)))
            used.append(s); why.append(f"{s['kind']}（字高 {c / w:.3f} 画宽）"); break
        else:
            if li and placed:   # 没有平行标线：沿用第一句那条线的路面平面，往远处（画面上方）挪 1.8 行
                p0 = placed[0]; s = p0['stripe']; n = len(cs)
                c = min(p0['c'], 0.9 * w / (1.04 * n))
                fu, fv = 1.04 * n * c / s['L'], c / s['S']
                vc = 0.5 - 1.8 * p0['c'] / s['S']
                if c >= 0.03 * w:
                    placed.append(dict(stripe=s, chars=cs, c=c, rect=(0.5 - fu / 2, vc - fv / 2, 0.5 + fu / 2, vc + fv / 2)))
                    why.append(f"第一句上方的同一片路面（字高 {c / w:.3f} 画宽）")
    return placed, why, '' if placed else '标线太细或太远，字会小于 0.03 画宽'


# ---------- 找地面上的落点（emoji、贴纸、粉笔爱心共用；渲染和编排复核共用） ----------
def ground_box(frame, fg0=None):
    """地面区域：开放词表检测认不出「地面」这种大片表面，改用颜色：取画面底部 15%（扣掉人和动物）的中位色当种子，
    和它颜色接近、并且连着画面底边的那一大块就是地面（球场漆面、柏油、石板、草地都成立）。fg0 是这一帧前景蒙版（0-1）或 None。
    返回 (外接框, 蒙版) 或 None，都是 frame 的像素坐标。"""
    h, w = frame.shape[:2]
    sm = cv2.medianBlur(cv2.resize(frame, (270, 360), interpolation=cv2.INTER_AREA), 7)
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB).astype(np.float32)
    fgs = cv2.resize(fg0, (270, 360)) > 0.5 if fg0 is not None else np.zeros((360, 270), bool)
    seed = lab[306:][~fgs[306:]]
    if len(seed) < 500: return None
    d = np.linalg.norm(lab - np.median(seed, axis=0), axis=2)
    m = ((d < 16) | fgs).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m, 4)
    ids = [i for i in range(1, n) if st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT] >= 355]
    if not ids: return None
    i = max(ids, key=lambda i: st[i, cv2.CC_STAT_AREA])
    g = (lab_ == i) & ~fgs
    if g.mean() < 0.12: return None
    ys, xs = np.nonzero(g)
    box = [np.percentile(xs, 2) / 270 * w, np.percentile(ys, 2) / 360 * h, np.percentile(xs, 98) / 270 * w, h]
    return box, cv2.resize(g.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)


def _on_ground(gm, xy):
    h, w = gm.shape[:2]
    x, y = int(np.clip(xy[0], 0, w - 1)), int(np.clip(xy[1], 0, h - 1))
    return bool(gm[y, x])


def _free(fg, xy, r, k0, k1):
    """这个点在整段里是否都没被人、动物盖住。"""
    for k in range(k0, k1, 3):
        m = fg(k)
        if m is None: return True
        x0, y0 = int(max(0, xy[0] - r)), int(max(0, xy[1] - r))
        if m[y0:int(xy[1] + r), x0:int(xy[0] + r)].mean() > 0.15: return False
    return True


def emoji_spot(frames, fg, k0, k1):
    """emoji 贴地的落点：地上的白漆圈 → 主体脚边的空地 → 认出的地面正中。返回 (x, y, 说明, 地面框或 None)，认不出地面返回 None。"""
    h, w = frames[k0].shape[:2]
    size = ORANGE_H * w
    x, y = _ground_anchor(frames[k0])
    if (x, y) != (0.5 * w, 0.67 * h): return x, y, '地上的白漆圈', None
    gg = ground_box(frames[k0], fg(k0))
    if gg is None: return None
    gb, gm = gg
    feet = [p for p in _feet(fg, k0, min(k1, k0 + 1)) if gb[1] <= p[1] <= gb[3]]
    if feet:                # 主体脚边：脚底点往画面中间一侧挪开 0.9 个 emoji
        fx_, fy_ = max(feet, key=lambda p: p[1])
        sd = 1 if fx_ < w / 2 else -1
        x, y = fx_ + sd * 0.9 * size, fy_ - 0.35 * size; where = '主体脚边的空地'
    else:
        x, y = (gb[0] + gb[2]) / 2, gb[1] + 0.6 * (gb[3] - gb[1]); where = '认出的地面'
    for dx in (0, 1.2, -1.2, 2.4, -2.4):
        if _on_ground(gm, (x + dx * size, y)) and _free(fg, (x + dx * size, y), 0.5 * size, k0, k1): x += dx * size; break
    return float(np.clip(x, 0.6 * size, w - 0.6 * size)), float(np.clip(y, gb[1] + 0.5 * size, h - 0.5 * size)), where, gb


def heart_spot(frames, fg, k0, k1):
    """粉笔爱心的落点：地面中下部，别画在人脚、伞尖正下方。返回 (x, y) 或 None。"""
    h, w = frames[k0].shape[:2]
    gg = ground_box(frames[k0], fg(k0))
    if gg is None: return None
    gb, gm = gg
    r = 0.1 * w
    x, y = (gb[0] + gb[2]) / 2, gb[1] + 0.55 * (gb[3] - gb[1])
    for dx in (0, 1.5, -1.5, 3, -3):
        if _on_ground(gm, (x + dx * r, y)) and _free(fg, (x + dx * r, y), r, k0, k1): x += dx * r; break
    return float(np.clip(x, 1.2 * r, w - 1.2 * r)), float(np.clip(y, gb[1] + r, h - 1.6 * r))


def sticker_spots(frames, fg, k0, k1):
    """两张模切贴纸的落点（STICKER_AT，地面区域内比例）：被主体挡住或不在地面上就换到地面另一侧。
    返回 ([(x, y, 角度, 缩放)], 俯拍?, 失败原因)。"""
    h, w = frames[k0].shape[:2]
    gg = ground_box(frames[k0], fg(k0))
    if gg is None: return [], False, '画面里认不出地面'
    gb, gm = gg
    gw, gh = gb[2] - gb[0], gb[3] - gb[1]
    lying = gb[1] < 0.3 * h                     # 俯拍（地面占满画面）贴纸正对镜头；平视时按透视压扁
    spots = []
    for i, (ux, uy, ang) in enumerate(STICKER_AT):
        x, y = gb[0] + ux * gw, gb[1] + uy * gh
        if not (_free(fg, (x, y), 0.5 * STICKER_W * w, k0, k1) and _on_ground(gm, (x, y))):
            x = gb[0] + (1 - ux) * gw
        if not _on_ground(gm, (x, y)): return [], lying, '地面上放不下两张贴纸'
        spots.append((x, y, ang, 1.0 if lying or i == 0 else 0.8))
    return spots, lying, ''


GROUND_MODES = (('歌词', 'lyric'), ('标线', 'lyric'), ('贴纸', 'sticker'), ('emoji', 'emoji'), ('橘子', 'emoji'))


class GroundDecor(Track):
    NEEDS = {0: {'fg': {'labels': ['person', 'dog', 'cat', 'bicycle', 'foot', 'deer', 'cow', 'horse', 'sheep', 'bird', 'animal']}}}

    def __init__(self, spec, env):
        super().__init__(spec, env)
        self.mode = _mode(spec, GROUND_MODES, 'lyric' if env['tpl'].get('lyrics') else 'emoji')
        self.state = {}

    def slot_ready(self, ctx, rel):
        if rel != 0: return
        k0, k1 = _krange(ctx, self.t0, self.t1)
        self.state = dict(k0=k0, k1=k1)
        getattr(self, '_ready_' + self.mode)(ctx, k0, k1)

    @staticmethod
    def _fg(ctx):
        return lambda k: ctx.mask('fg', k)

    def draw(self, ctx, rel, k, t, top, behind):
        if rel == 0 and self.state.get('on'): getattr(self, '_draw_' + self.mode)(ctx, k, t, behind)

    # ---------- 歌词印在标线上 ----------
    def _ready_lyric(self, ctx, k0, k1):
        w, h = self.w, self.h
        lines = lines_for(self.env, self.spec, self.t0, self.t1)
        if not lines: _log('D8', '这段没有在唱的歌词，不画'); return
        feet = _feet(self._fg(ctx), k0, k1)
        placed, why, err = lyric_place(ctx.frames[k0], lines, feet)
        if err: _log('D8', err + '，不画'); return
        f = _ttc('Songti.ttc', 'Songti TC Bold' if self.env['tpl'].get('lyrics_display') else 'Songti SC Bold', 120)
        for p in placed:
            p['quads'] = _track_quad(ctx.frames, p['stripe']['quad'], k0, k1)
        # 标线在画面底部、或镜头往前走路面往下移时：字沿同一路面往远处（画面上方）挪，整段每一帧都不进底部水印区、不被底边裁掉；同一条线上的几句一起挪
        for _ in range(20):
            p = placed[0]; u0, v0, u1, v1 = p['rect']
            pts = [cv2.perspectiveTransform(np.float32([[[u0, v0], [u1, v0], [u1, v1], [u0, v1]]]), _unit_H(q))[0] for q in p['quads'][k0:k1:2]]
            worst = max(float(q[:, 1].max()) for q in pts)
            left, right = min(float(q[:, 0].min()) for q in pts), max(float(q[:, 0].max()) for q in pts)
            du = 0.08 * (u1 - u0) * ((left < 0.02 * w) - (right > 0.98 * w))        # 整段有一帧出了左 / 右边，就沿标线往里挪
            dv = 0.5 * (v1 - v0) if worst > 0.88 * h else 0.0
            if not du and not dv: break
            for q in placed:
                if q['stripe'] is p['stripe']: a_, b_, c_, d_ = q['rect']; q['rect'] = (a_ + du, b_ - dv, c_ + du, d_ - dv)
        cp = 120
        for p in placed:
            glyphs = []
            for ch, on in p['chars']:
                im = Image.new('L', (cp, cp), 0)
                ImageDraw.Draw(im).text((cp / 2, cp / 2), ch, font=f, fill=255, anchor='mm')
                glyphs.append(np.array(im, np.float32) / 255)
            p['glyphs'], p['cp'] = glyphs, cp
        # 字底下是亮的漆面（黄线、白线）就印深色字（原片）；挪到深色柏油上就印白漆字，不然黑字压黑地看不见
        for p in placed:                                  # 按整段（起、中、止三帧）字底下的路面明暗定
            u0, v0, u1, v1 = p['rect']; lum = []
            for k in (k0, (k0 + k1) // 2, max(k0, k1 - 1)):
                g0 = cv2.cvtColor(ctx.frames[k], cv2.COLOR_RGB2GRAY)
                poly = cv2.perspectiveTransform(np.float32([[[u0, v0], [u1, v0], [u1, v1], [u0, v1]]]), _unit_H(p['quads'][k]))[0].astype(np.int32)
                mk = np.zeros_like(g0); cv2.fillConvexPoly(mk, poly, 1)
                if mk.any(): lum.append(float(np.median(g0[mk > 0])))
            p['white'] = bool(lum and np.median(lum) < 110)
        self.state.update(on=True, placed=placed)
        _log('D8', f"歌词印在{'、'.join(why)}上，{'按脚底位置对齐' if feet else '居中'}，平面跟踪 + 前景遮挡")

    def _draw_lyric(self, ctx, k, t, behind):
        w, h = self.w, self.h
        base = ctx.frames[k].astype(np.float32)
        acc = np.zeros((h, w), np.float32); accw = np.zeros((h, w), np.float32)
        for p in self.state['placed']:
            al = [_reveal(t, on) for _, on in p['chars']]
            if max(al) <= 0: continue
            cp, adv = p['cp'], int(p['cp'] * 1.04)
            strip = np.zeros((cp, adv * len(al)), np.float32)
            for i, (g, a) in enumerate(zip(p['glyphs'], al)):
                strip[:, i * adv + (adv - cp) // 2:i * adv + (adv - cp) // 2 + cp] = g * a
            u0, v0, u1, v1 = p['rect']
            dst = cv2.perspectiveTransform(np.float32([[[u0, v0], [u1, v0], [u1, v1], [u0, v1]]]), _unit_H(p['quads'][k]))[0]
            Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [strip.shape[1], 0], [strip.shape[1], cp], [0, cp]]), dst)
            wp = cv2.warpPerspective(strip, Hm, (w, h), flags=cv2.INTER_LINEAR)
            if p.get('white'): accw = np.maximum(accw, wp)
            else: acc = np.maximum(acc, wp)
        if not acc.any() and not accw.any(): return
        if acc.any():
            acc = cv2.GaussianBlur(acc, (0, 0), 0.6 * self.S) * 0.92
            rgb = base * INK / 255                                     # 正片叠底：漆面纹理、裂缝从字里透出来
            behind.alpha_composite(Image.fromarray(np.dstack([rgb, acc[..., None] * 255]).clip(0, 255).astype(np.uint8), 'RGBA'))
        if accw.any():
            accw = cv2.GaussianBlur(accw, (0, 0), 0.6 * self.S) * 0.9
            rgb = 225 + base * 0.12                                    # 白漆：带一点路面纹理，不是纯白贴纸
            behind.alpha_composite(Image.fromarray(np.dstack([rgb, accw[..., None] * 255]).clip(0, 255).astype(np.uint8), 'RGBA'))

    def _hook_has_emoji(self):
        hk = dict(self.env['tpl'].get('hook') or {}, **(self.env['plan'].get('hook') or {}))
        return hk.get('type') == 'A5' and hk.get('t0', 0) < self.t1 and hk.get('t1', 0) > self.t0

    # ---------- emoji 贴地 ----------
    def _ready_emoji(self, ctx, k0, k1):
        if self._hook_has_emoji(): _log('D8', '开场 A5 已经把 🍊 贴在地上，这里不重复画'); return
        w, h = self.w, self.h
        ch = self.spec.get('emoji', '🍊')
        size = ORANGE_H * w
        img = orange_img(ch, size) if ch == '🍊' else _soft(props.emoji(ch, size), size / 300)
        got = emoji_spot(ctx.frames, self._fg(ctx), k0, k1)
        if got is None: _log('D8', '画面里认不出地面，emoji 不贴'); return
        x, y, where, gb = got
        q = 0.06 * w
        quads = _track_quad(ctx.frames, [(x - q, y - q), (x + q, y - q), (x + q, y + q), (x - q, y + q)], k0, ctx.n)
        # 平视镜头里真东西都有影子（狗、人脚下），emoji 也补一块很淡的接地影；俯拍（原片）不加
        low = gb is not None and gb[1] > 0.3 * h
        self.state.update(on=True, img=self._with_contact(img) if low else img, quads=quads)
        _log('D8', f"{ch} 放在{where}，贴地平面跟踪{'，补接地影' if low else ''}")

    @staticmethod
    def _with_contact(img):
        """在贴图底下加一块扁椭圆接地影（宽 0.8、高 0.16 个贴图宽，35% 黑，柔化），返回中心不变的新贴图。"""
        W_, H_ = img.width, img.height
        pad = int(0.15 * W_)
        out = Image.new('RGBA', (W_, H_ + 2 * pad), (0, 0, 0, 0))
        sh = Image.new('L', out.size, 0)
        ImageDraw.Draw(sh).ellipse([0.1 * W_, pad + 0.9 * H_ - 0.08 * W_, 0.9 * W_, pad + 0.9 * H_ + 0.08 * W_], fill=int(0.35 * 255))
        sh = Image.fromarray(cv2.GaussianBlur(np.array(sh), (0, 0), 0.05 * W_))
        layer = Image.new('RGBA', out.size, (0, 0, 0, 0)); layer.putalpha(sh)
        out.alpha_composite(layer); out.alpha_composite(img, (0, pad))
        return out

    def _draw_emoji(self, ctx, k, t, behind):
        qd = self.state['quads'][k]
        paste(behind, self.state['img'], tuple(np.mean(qd, axis=0)), math.degrees(math.atan2(qd[1][1] - qd[0][1], qd[1][0] - qd[0][0])))

    # ---------- 地上的粉笔爱心（第一人称夏日 2.83 秒） ----------
    def _ready_chalk_heart(self, ctx, k0, k1):
        w, h = self.w, self.h
        got = heart_spot(ctx.frames, self._fg(ctx), k0, k1)
        if got is None: _log('D8', '画面里认不出地面，粉笔爱心不画'); return
        x, y = got
        q = 0.06 * w
        self.state.update(on=True, quads=_track_quad(ctx.frames, [(x - q, y - q), (x + q, y - q), (x + q, y + q), (x - q, y + q)], k0, ctx.n))
        _log('D8', '粉笔爱心画在地面空地上，贴地平面跟踪，前景能压住它')

    def _draw_chalk_heart(self, ctx, k, t, behind):
        qd = self.state['quads'][k]
        img, _ = ov.doodle('heart_burst', t - self.t0, scale=self.S, wobble=False)
        paste(behind, img, tuple(np.mean(qd, axis=0)), math.degrees(math.atan2(qd[1][1] - qd[0][1], qd[1][0] - qd[0][0])))

    # ---------- 模切贴纸当落叶 ----------
    def _ready_sticker(self, ctx, k0, k1):
        w, h = self.w, self.h
        got, lying, err = sticker_spots(ctx.frames, self._fg(ctx), k0, k1)
        if err: _log('D8', f"{err}，贴纸不贴"); return
        sy = 1.0 if lying else 0.55
        q = 0.08 * w
        spots = [dict(xy=(x, y), ang=ang, sc=sc, quads=_track_quad(ctx.frames, [(x - q, y - q), (x + q, y - q), (x + q, y + q), (x - q, y + q)], k0, ctx.n))
                 for x, y, ang, sc in got]
        self.state.update(on=True, img=self._sticker(self.spec.get('emoji', '🧸')), spots=spots, sy=sy)
        _log('D8', f"模切贴纸 {self.spec.get('emoji', '🧸')} 躺在地上，第二张翻飞飘落；{'俯拍正贴' if lying else '平视按透视压扁'}")

    def _sticker(self, ch):
        """模切贴纸：emoji 外一圈米黄模切边（约 0.011 画宽，原片 (250,240,222)）加很淡的贴地投影。"""
        Wd = STICKER_W * self.w
        r = max(2, int(0.011 * self.w))
        em = props.emoji(ch, Wd - 2 * r)
        im = Image.new('RGBA', (em.width + 2 * r + 4, em.height + 2 * r + 4), (0, 0, 0, 0))
        im.alpha_composite(em, (r + 2, r + 2))
        a = cv2.dilate(np.array(im.split()[3]), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        a = cv2.GaussianBlur(a, (0, 0), 0.8)
        edge = Image.new('RGBA', im.size, (250, 240, 222, 0)); edge.putalpha(Image.fromarray(a))
        edge.alpha_composite(im)
        out, _ = props.drop_shadow(edge, blur=max(2, int(4 * self.S)), offset=(int(2 * self.S), int(3 * self.S)), opacity=0.3)
        return out

    def _draw_sticker(self, ctx, k, t, behind):
        st = self.state; k0 = st['k0']
        for i, sp in enumerate(st['spots']):
            qd = sp['quads'][k]
            c = np.mean(qd, axis=0)
            gang = math.degrees(math.atan2(qd[1][1] - qd[0][1], qd[1][0] - qd[0][0]))
            if i == 0:
                paste(behind, st['img'], tuple(c), sp['ang'] + gang, sx=sp['sc'], sy=sp['sc'] * st['sy']); continue
            j = k - k0 - FLUTTER_IN
            if j < 0: continue
            if j < FLUTTER_N:       # 翻飞：从右边框外斜着飘进来，横向宽度 |cos| 压到 20% 翻一面，转角从 35° 收到落定角度
                u = ease_in_out(j / FLUTTER_N)           # 原片 f425→f431：先慢后快飘进来再落定（x 1.0→0.92→0.65→0.33）
                p = (self.w * 1.08 + (c[0] - self.w * 1.08) * u, c[1] - 0.18 * self.h * (1 - u) ** 1.5)
                cs_ = math.cos(math.pi * j / FLUTTER_N)
                img = st['img'].transpose(Image.FLIP_LEFT_RIGHT) if cs_ < 0 else st['img']
                paste(behind, img, p, 35 + (sp['ang'] - 35) * u + gang, sx=sp['sc'] * max(0.2, abs(cs_)), sy=sp['sc'] * (1 - (1 - st['sy']) * u))
            else:
                paste(behind, st['img'], tuple(c), sp['ang'] + gang, sx=sp['sc'], sy=sp['sc'] * st['sy'])


# ======================================================================
# D9 手持叶子、卡片
# ======================================================================
HELD_V = ['leaf', 'card', 'paper', 'ticket', 'postcard', 'book', 'phone', 'tumbler', 'cup', 'bowl', 'can', 'bottle', 'box', 'hand']
HELD_RANK = {'leaf': 0, 'card': 1, 'paper': 1, 'ticket': 1, 'postcard': 1, 'book': 2, 'phone': 2,
             'tumbler': 3, 'cup': 3, 'bowl': 3, 'can': 3, 'bottle': 4, 'box': 4}
HELD_ZH = {'leaf': '叶子', 'card': '卡片', 'paper': '纸', 'ticket': '票', 'postcard': '明信片', 'book': '书', 'phone': '手机背面',
           'tumbler': '杯身', 'cup': '杯身', 'bowl': '碗', 'can': '罐子', 'bottle': '瓶身', 'box': '盒子'}
BIG_CHAR, SMALL_CHAR = 0.26, 0.17       # 原片叶面：叶脉左侧大字、右侧小字的字高 / 叶宽（叶宽 0.35W，字 9%W、6%W）
SMALL_OF_BIG = SMALL_CHAR / BIG_CHAR
GLOW_GAIN, GLOW_ADD = 0.9, np.array((95, 55, 15), np.float32)   # 打光：原色 ×(1+0.9L) + 暖光；褐叶 (150,80,45) 正中亮到 (255,207,100)、边缘 (255,143,72)
GLOW_HALO = 6.0                         # 外发光半径 px@1080
INK_ON, WHITE_BELOW = 130, 80           # 排字区底色中位亮度：≥130（白卡、纸；整片压暗曝光后白纸约 130-200）印深色实字；<80（深色叶子、手机背面）发光白字；中间是原片的暖光打字
HELD_INK = np.array((34, 30, 40), np.float32)   # 印上去的深色字，正片叠底，纸纹透出来
BLANK_GRAD = 18                         # 空白处：局部亮度起伏（Sobel 幅值 /4，σ1.5 平滑）低于它；纸面噪点 3-8、叶脉 10-20，印刷字和条码边 30 以上
BLANK_PAD = 0.05                        # 印刷字、条码、手指、轮廓边往外让开 物体短边 × 0.05
CHAR_MIN_HELD = 0.035                   # 手持面上的字高下限 / 画宽


def _pca(m):
    ys, xs = np.nonzero(m > 127)
    if len(xs) < 30: return None
    c = np.array([xs.mean(), ys.mean()])
    cov = np.cov(np.stack([xs - c[0], ys - c[1]]))
    ev, evec = np.linalg.eigh(cov)
    a = evec[:, 1]
    return c, math.atan2(a[1], a[0]), len(xs)


def _axes(m0):
    """物体主轴 → 字的「上」和「右」：主轴、横轴四个方向里最朝画面上方的那个当上（字最多歪 45°）。"""
    g0 = _pca(m0)
    if g0 is None: return None
    a = np.array([math.cos(g0[1]), math.sin(g0[1])])
    up = min([a, -a, np.array([-a[1], a[0]]), np.array([a[1], -a[0]])], key=lambda v: v[1])
    return g0, up, np.array([-up[1], up[0]])


def find_held(sm0, smm):
    """两张分析小图（第 k0 帧和半段后一帧，layers.MW×MH）里找手里拿着的面：叶子 → 卡片纸张票 → 书、手机 → 杯身、碗。
    物体框和认出的手挨着、或者半段里它比背景多挪动了（在手里晃）才算拿着。返回 (物体, 失败原因)。"""
    det = _detect([sm0, smm], HELD_V, conf=0.1)
    if det is None: return None, '没装识别环境'
    hands = [o['box'] for o in det[0] if o['label'] == 'hand']
    later = [o for o in det[1] if o['label'] != 'hand']
    # 手持拍摄时整幅画面都在动：物体的位移要扣掉镜头本身的位移（画面里其他认出的东西位移的中位数，没有就用两帧整体相位相关），
    # 比背景多动才算在手里晃；置信度不到 0.2 的框本身就在抖，不用这条
    def ctr(b): return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    shifts = []
    for o in det[0]:
        m_ = [x for x in later if x['label'] == o['label']]
        if o['label'] != 'hand' and m_:
            x = min(m_, key=lambda x: np.hypot(*np.subtract(ctr(x['box']), ctr(o['box']))))
            shifts.append(np.subtract(ctr(x['box']), ctr(o['box'])))
    if len(shifts) >= 3: cam = tuple(np.median(shifts, axis=0))
    else:
        g0, g1 = (cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in (sm0, smm))
        (sx, sy), _ = cv2.phaseCorrelate(g0, g1)
        cam = (sx / sm0.shape[1], sy / sm0.shape[0])
    cands = []
    for o in det[0]:
        if o['label'] == 'hand': continue
        b = o['box']; ar = (b[2] - b[0]) * (b[3] - b[1])
        if not 0.01 <= ar <= 0.45: continue
        held = any(min(b[2], hb[2] + .03) > max(b[0], hb[0] - .03) and min(b[3], hb[3] + .03) > max(b[1], hb[1] - .03) for hb in hands)
        if not held and o['conf'] >= 0.2:            # 没认出手：物体在半段里挪动了（在手里晃）也算拿着
            mv = [abs((x['box'][0] + x['box'][2] - b[0] - b[2]) / 2 - cam[0]) + abs((x['box'][1] + x['box'][3] - b[1] - b[3]) / 2 - cam[1])
                  for x in later if x['label'] == o['label']]
            held = bool(mv) and 0.025 < min(mv) < 0.3
        if held: cands.append((HELD_RANK.get(o['label'], 5), -ar, o))
    if not cands: return None, '画面里没有手里拿着的叶子、卡片、纸、书、手机或杯子'
    cands.sort(key=lambda x: (x[0], x[1]))
    return cands[0][2], ''


def _blank(m0, rgb):
    """物体轮廓里能排字的空白处（bool，分析小图坐标）：轮廓往里收一圈；印刷字、条码、手指边这类亮度起伏大的地方和皮肤色
    往外让开一圈去掉。返回 (空白处, 物体短边)。"""
    inside = (m0 > 127).astype(np.uint8)
    dt = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    short = 2.0 * float(dt.max())                       # 物体短边 ≈ 最大内切圆直径
    pad = max(2, int(round(BLANK_PAD * short)))
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gm = cv2.GaussianBlur(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) / 4, (0, 0), 1.5)
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    skin = (ycc[..., 1] >= 138) & (ycc[..., 1] <= 178) & (ycc[..., 2] >= 80) & (ycc[..., 2] <= 128)
    busy = ((gm > BLANK_GRAD) | skin).astype(np.uint8) * inside
    busy = cv2.dilate(busy, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1,) * 2))
    return (dt > pad) & (busy == 0), short


def _text_plan(n, L, S, w):
    """排字区 L（沿「上」）× S（横向）里放 n 个字：沿长的方向排；字少（竖排 ≤3、横排 ≤4）一列/一行，
    否则前 60% 一列大字、其余一列小字（原片叶面的大小两列）。返回 dict(c 大字高, vert, cols 每列字数)，c 是像素。"""
    vert = L >= S
    along, across = (L, S) if vert else (S, L)
    n = min(n, 10)
    if n <= (3 if vert else 4):
        return dict(c=min(0.8 * across, 0.9 * along / (1.05 * n), 0.11 * w), vert=vert, cols=[n])
    n1 = math.ceil(n * 0.6)
    c = min(0.9 * across / (1.15 + SMALL_OF_BIG), 0.9 * along / (1.05 * n1), 0.9 * along / (1.05 * (n - n1) * SMALL_OF_BIG + 0.9), 0.11 * w)
    return dict(c=c, vert=vert, cols=[n1, n - n1])


def _max_rects(ok):
    """bool 网格里所有极大矩形（不能再往任何方向扩）：逐行累计柱高，单调栈出栈时得到以这一行为底的最宽矩形。
    返回 [(上, 左, 高, 宽)]。"""
    H_, W_ = ok.shape
    hgt = np.zeros(W_ + 1, int)
    out = []
    for i in range(H_):
        hgt[:W_] = np.where(ok[i], hgt[:W_] + 1, 0)
        st = []
        for j in range(W_ + 1):
            start = j
            while st and st[-1][1] > hgt[j]:
                s0, hh = st.pop()
                out.append((i - hh + 1, s0, hh, j - s0)); start = s0
            if hgt[j] and (not st or st[-1][1] < hgt[j]): st.append((start, hgt[j]))
    return out


def text_area(m0, rgb, n):
    """手持面上的排字区（渲染和编排复核共用；坐标都是分析小图 layers.MW×MH）：在物体轮廓里最大的空白处（避开印刷字、条码、手指）
    找一块沿字的「上」方向摆正的矩形，按 n 个字能排到的字号挑最大的那块。
    返回 dict(c=矩形中心, up, r, L=沿上的长, S=横向宽, plan=_text_plan 结果, lum=底色中位亮度) 或 None。"""
    ax = _axes(m0)
    if ax is None: return None
    g0, up, r = ax
    ok, short = _blank(m0, rgb)
    if not ok.any(): return None
    ys, xs = np.nonzero(ok)
    c = np.array([xs.mean(), ys.mean()])
    R = float(np.max(np.hypot(xs - c[0], ys - c[1]))) + 2
    st = max(1.0, R / 90)                               # 摆正后的网格：约 180×180 格
    nn = int(2 * R / st) + 1
    jj, ii = np.meshgrid(np.arange(nn) - nn / 2, np.arange(nn) - nn / 2)
    mx = (c[0] + st * (jj * r[0] - ii * up[0])).astype(np.float32)          # 网格往下走 = 沿 -up
    my = (c[1] + st * (jj * r[1] - ii * up[1])).astype(np.float32)
    grid = cv2.remap(ok.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderValue=0) > 0
    W_ = m0.shape[1]
    best = None
    for top, left, hh, ww in _max_rects(grid):
        if hh < 3 or ww < 3: continue
        pl = _text_plan(n, hh * st, ww * st, W_)
        key = (pl['c'], hh * ww)
        if best is None or key > best[0]: best = (key, top, left, hh, ww, pl)
    if best is None: return None
    _, top, left, hh, ww, pl = best
    ci, cj = top + hh / 2 - nn / 2, left + ww / 2 - nn / 2
    cen = c + st * (cj * r - ci * up)
    L, S_ = hh * st, ww * st
    q = np.float32([cen + up * L / 2 - r * S_ / 2, cen + up * L / 2 + r * S_ / 2, cen - up * L / 2 + r * S_ / 2, cen - up * L / 2 - r * S_ / 2])
    mk = np.zeros(m0.shape, np.uint8); cv2.fillConvexPoly(mk, q.astype(np.int32), 1)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lum = float(np.median(g[(mk > 0) & (m0 > 127)])) if ((mk > 0) & (m0 > 127)).any() else float(np.median(g[m0 > 127]))
    return dict(c=cen, up=up, r=r, L=L, S=S_, plan=pl, lum=lum)


def _box_mask(sm, box):
    """没有逐帧抠图时按检测框估物体轮廓（编排复核用）：框里和框中间一半区域中位色相近的像素，取最大的一块，
    再和框的内切椭圆取交集（框角上的背景不算）。比真实轮廓小，排字区跟着偏小，判断偏保守。"""
    H_, W_ = sm.shape[:2]
    x0, y0, x1, y1 = int(box[0] * W_), int(box[1] * H_), int(math.ceil(box[2] * W_)), int(math.ceil(box[3] * H_))
    if x1 - x0 < 8 or y1 - y0 < 8: return np.zeros((H_, W_), np.uint8)
    lab = cv2.cvtColor(cv2.medianBlur(sm, 5), cv2.COLOR_RGB2LAB).astype(np.float32)
    cw, ch = (x1 - x0) // 4, (y1 - y0) // 4
    seed = np.median(lab[y0 + ch:y1 - ch, x0 + cw:x1 - cw].reshape(-1, 3), axis=0)
    near = (np.linalg.norm(lab - seed, axis=2) < 22).astype(np.uint8)
    ell = np.zeros((H_, W_), np.uint8)
    cv2.ellipse(ell, ((x0 + x1) // 2, (y0 + y1) // 2), ((x1 - x0) // 2, (y1 - y0) // 2), 0, 0, 360, 1, -1)
    m = cv2.morphologyEx(near * ell, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1: return np.zeros((H_, W_), np.uint8)
    return (lab_ == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8) * 255


HELD_MODES = (('小组件', 'widget'), ('播放器', 'widget'))


class HeldSurface(Track):
    def __init__(self, spec, env):
        super().__init__(spec, env)
        self.mode = _mode(spec, HELD_MODES, 'glow')
        self.state = {}

    def slot_ready(self, ctx, rel):
        if rel != 0: return
        k0, k1 = _krange(ctx, self.t0, self.t1)
        self.state = dict(k0=k0, k1=k1)
        eid = 'D9'
        if self.mode == 'glow':
            lines = lines_for(self.env, self.spec, self.t0, self.t1, n=1)
            if not lines: _log(eid, '这段没有在唱的歌词，不画'); return
        km = min(k1 - 1, k0 + max(3, (k1 - k0) // 2))
        obj, why = find_held(*_small([ctx.frames[k0], ctx.frames[km]]))
        if obj is None: _log(eid, why + '，不画'); return
        sm = _small(ctx.frames[k0:k1])
        ms = _segment(sm, obj['box'])
        if ms is None or (ms[0] > 127).mean() < 0.005: _log(eid, f"{HELD_ZH.get(obj['label'])}抠不出轮廓，不画"); return
        w, h = self.w, self.h
        s = w / layers.MW
        name = HELD_ZH.get(obj['label'], obj['label'])
        g0, up, r = _axes(ms[0])
        # 第 k0 帧物体的主体区域（跟踪、小组件用）：从轮廓里最深的一点出发，沿「上」、横向量到轮廓边（被画面切掉的部分不算）
        m0 = (ms[0] > 127).astype(np.uint8)
        dt = cv2.distanceTransform(m0, cv2.DIST_L2, 5)
        cy, cx = np.unravel_index(np.argmax(dt), dt.shape)

        def reach(p, d):
            n_ = 0
            while True:
                q = p + d * (n_ + 1)
                if not (0 <= q[0] < m0.shape[1] and 0 <= q[1] < m0.shape[0]) or not m0[int(q[1]), int(q[0])]: return n_
                n_ += 1
        p0 = np.array([cx, cy], float)
        lu, ld = reach(p0, up), reach(p0, -up)
        p0 = p0 + up * (lu - ld) / 2                       # 移到主轴弦的中点
        lr, ll = reach(p0, r), reach(p0, -r)
        p0 = p0 + r * (lr - ll) / 2
        L, S_ = (lu + ld) * s, (lr + ll) * s
        c0 = p0 * s
        if self.mode == 'glow':
            ta = text_area(ms[0], sm[0], len(lines[0]))
            if ta is None or ta['plan']['c'] < CHAR_MIN_HELD * layers.MW:
                sz = f"（空白处 {ta['L'] / layers.MW:.2f}×{ta['S'] / layers.MW:.2f} 画宽）" if ta else ''
                _log(eid, f"手里的{name}上没有够大的空白处{sz}，字会小于 {CHAR_MIN_HELD} 画宽，不画"); return
        # 逐帧变换（第 k0 帧 → 第 k 帧）：优先用面上纹理的平面跟踪（有透视），跟丢或和轮廓对不上就退回轮廓的位移、转角、缩放
        inner = [c0 + (-0.25 * S_) * r + (0.3 * L) * up, c0 + (0.25 * S_) * r + (0.3 * L) * up,
                 c0 + (0.25 * S_) * r - (0.3 * L) * up, c0 + (-0.25 * S_) * r - (0.3 * L) * up]
        qs = layers.plane_track(ctx.frames[k0:k1], inner, 0)
        T, prev_ang, nh, n_sim = [], g0[1], 0, 0
        for j in range(k1 - k0):
            g = _pca(ms[min(j, len(ms) - 1)])
            if g is None: T.append(T[-1] if T else np.eye(3)); continue
            da = g[1] - prev_ang
            da = (da + math.pi / 2) % math.pi - math.pi / 2           # 主轴方向不分正反：取和上一帧最接近的那个
            prev_ang += da
            sc = math.sqrt(g[2] / g0[2])
            rot = prev_ang - g0[1]
            R = np.array([[sc * math.cos(rot), -sc * math.sin(rot)], [sc * math.sin(rot), sc * math.cos(rot)]])
            ck, cc0 = np.array(g[0]) * s, np.array(g0[0]) * s
            Ts = np.eye(3); Ts[:2, :2] = R; Ts[:2, 2] = ck - R @ cc0
            Hm = cv2.getPerspectiveTransform(np.float32(inner), np.float32(qs[j]))
            mk = cv2.resize(ms[min(j, len(ms) - 1)], (w, h))
            pc = np.mean(qs[j], axis=0)
            area_r = cv2.contourArea(np.float32(qs[j])) / max(1e-6, cv2.contourArea(np.float32(inner)))
            ok = (0 <= pc[0] < w and 0 <= pc[1] < h and mk[int(pc[1]), int(pc[0])] > 127 and 0.6 < area_r / sc ** 2 < 1.6
                  and np.linalg.norm(pc - (Ts @ np.r_[np.mean(inner, axis=0), 1])[:2]) < 0.15 * L)
            T.append(Hm if ok else Ts); nh += ok; n_sim += not ok
        self.state.update(T=T, masks=ms, up=up, r=r, c0=c0, L=L, S=S_)
        if self.mode == 'widget':
            self.state['img'] = now_playing_widget(int(NP_MAX * w), self.env.get('cover'), *song_parts(self.env['tpl'], self.env['plan']))
            self.state['on'] = True
            _log(eid, f'小组件落在手里的{name}上跟着走（平面跟踪 {nh} 帧、轮廓跟踪 {n_sim} 帧）'); return
        style = 'ink' if ta['lum'] >= INK_ON else 'white' if ta['lum'] < WHITE_BELOW else 'light'
        self.state.update(tc=ta['c'] * s, Lh=ta['L'] * s, Sw=ta['S'] * s, style=style)
        self._layout(lines[0], ta['plan'])
        self.state['on'] = True
        zh = {'ink': '亮底印深色实字', 'white': '暗底发光白字', 'light': '暖光打字'}[style]
        _log(eid, f"歌词「{''.join(c for c, _ in lines[0])}」印在手里的{name}最大的空白处（{ta['L'] / layers.MW:.2f}×{ta['S'] / layers.MW:.2f} 画宽，"
                  f"字高 {ta['plan']['c'] / layers.MW:.3f} 画宽，底色亮度 {ta['lum']:.0f} → {zh}；平面跟踪 {nh} 帧、轮廓跟踪 {n_sim} 帧）")

    def _layout(self, chars, plan):
        """排字区里排字：沿长的方向排（竖排 / 横排），一列居中，或大字一列 + 小字一列（小字列从大字第二个字的位置开始），整体居中。"""
        st, s = self.state, self.w / layers.MW
        Sw, Lh = st['Sw'], st['Lh']
        vert = plan['vert']
        along, across = (Lh, Sw) if vert else (Sw, Lh)
        chars = chars[:10]
        cols = [chars[:plan['cols'][0]], chars[plan['cols'][0]:]] if len(plan['cols']) > 1 else [chars]
        c1 = plan['c'] * s
        cs = [c1, c1 * SMALL_OF_BIG]
        wide = c1 if len(cols) == 1 else c1 * (1.15 + SMALL_OF_BIG)
        o0 = (across - wide) / 2
        span = max(1.05 * cs[ci] * len(col) + (0.9 * c1 if ci else 0) for ci, col in enumerate(cols))
        K = 2
        im = np.zeros((int(Lh * K), int(Sw * K)), np.float32)
        f = _ttc('Hiragino Sans GB.ttc', 'Hiragino Sans GB W6', 100)
        items = []
        for ci, col in enumerate(cols):
            c = cs[ci]
            o = o0 + c1 / 2 if ci == 0 else o0 + 1.15 * c1 + c / 2       # 列（行）中心在横向上的位置
            p = (along - span) / 2 + (0.9 * c1 if ci else 0) + c / 2
            for ch, on in col:
                x, y = (o, p) if vert else (p, o)
                items.append((ch, on, x * K, y * K, c * K)); p += 1.05 * c
        glyphs = []
        for ch, on, x, y, c in items:
            cp = int(c)
            g = Image.new('L', (cp, cp), 0)
            ImageDraw.Draw(g).text((cp / 2, cp / 2), ch, font=f.font_variant(size=int(cp * 0.95)), fill=255, anchor='mm')
            ga = np.array(g, np.float32) / 255
            if st['style'] != 'ink':         # 光打出来的字笔画加粗、端头变钝（原片笔画约字高 1/6）；印上去的字保持原字形
                ga = cv2.dilate(ga, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, cp // 13) | 1,) * 2))
            glyphs.append((ga, on, int(x - cp / 2), int(y - cp / 2)))
        st.update(text_shape=im.shape, glyphs=glyphs, K=K)

    def _text_to_frame(self, k):
        """文字图（「上」朝上摆正）→ 第 k 帧画面的 3×3 变换。"""
        st = self.state
        up, r, c0, Sw, Lh = st['up'], st['r'], st['tc'], st['Sw'], st['Lh']
        q0 = [c0 - r * Sw / 2 + up * Lh / 2, c0 + r * Sw / 2 + up * Lh / 2, c0 + r * Sw / 2 - up * Lh / 2, c0 - r * Sw / 2 - up * Lh / 2]
        Hh, Ww = st['text_shape']
        A = cv2.getPerspectiveTransform(np.float32([[0, 0], [Ww, 0], [Ww, Hh], [0, Hh]]), np.float32(q0))
        return st['T'][k - st['k0']] @ A

    def draw(self, ctx, rel, k, t, top, behind):
        st = self.state
        if rel != 0 or not st.get('on') or not st['k0'] <= k < st['k1']: return
        w, h = self.w, self.h
        j = k - st['k0']
        mk = cv2.GaussianBlur(cv2.resize(st['masks'][min(j, len(st['masks']) - 1)], (w, h)), (0, 0), 1.2 * self.S).astype(np.float32) / 255
        if self.mode == 'widget': return self._draw_widget(ctx, k, t, top)
        ink = st['style'] == 'ink'
        im = np.zeros(st['text_shape'], np.float32)
        for ga, on, x, y in st['glyphs']:
            a = _reveal(t, on)
            if not ink: a *= 1 + 0.3 * float(np.clip(1 - (t - on) * FPS / 4, 0, 1))      # 亮起那一下略过曝，像灯打上去
            if a <= 0: continue
            hh, ww = ga.shape
            sub = im[max(0, y):y + hh, max(0, x):x + ww]
            sub[:] = np.maximum(sub, ga[max(0, -y):max(0, -y) + sub.shape[0], max(0, -x):max(0, -x) + sub.shape[1]] * a)
        if not im.any(): return
        m = cv2.warpPerspective(im, self._text_to_frame(k), (w, h), flags=cv2.INTER_LINEAR)
        base = ctx.frames[k].astype(np.float32)
        if ink:                             # 印上去：正片叠底成深色，纸纹、反光从字里透出来
            L = np.clip(cv2.GaussianBlur(m, (0, 0), 0.5 * self.S), 0, 1) * mk * 0.95
            out = base * HELD_INK / 255
            top.alpha_composite(Image.fromarray(np.dstack([out.clip(0, 255), L[..., None] * 255]).astype(np.uint8), 'RGBA'))
            return
        L = cv2.GaussianBlur(m, (0, 0), 2.2 * self.S) + 0.45 * cv2.GaussianBlur(m, (0, 0), GLOW_HALO * self.S)
        L = np.clip(L, 0, 1.3) * mk                               # 严格裁在物体轮廓里（手指、边缘外面没有光）
        if st['style'] == 'white':          # 暗底：白芯 + 外发光，暖光在深色面上打不亮
            core = np.clip(cv2.GaussianBlur(m, (0, 0), 0.8 * self.S), 0, 1) * mk
            out = base + (250 - base) * core[..., None] + L[..., None] * np.float32((70, 66, 55))
        else:
            out = base * (1 + GLOW_GAIN * L[..., None]) + L[..., None] * GLOW_ADD      # 打光：叶脉纹理透过字可见
        a = np.clip(L * 12, 0, 1)
        top.alpha_composite(Image.fromarray(np.dstack([out.clip(0, 255), a[..., None] * 255]).astype(np.uint8), 'RGBA'))

    def _draw_widget(self, ctx, k, t, top):
        """小组件中心压在物体中心，宽 = 物体短边 0.66（苏州河：叶宽 0.35W、组件 0.23W），跟着物体位移、转角、缩放；落下来 5 帧（从上方 0.06 画高落下、放大回弹）。"""
        st = self.state
        T = st['T'][k - st['k0']]
        c = (T @ np.r_[st['c0'], 1]); c = c[:2] / c[2]
        e = (T @ np.r_[st['c0'] + st['up'] * 10, 1]); e = e[:2] / e[2]
        sc = np.linalg.norm(e - c) / 10
        ang = math.degrees(math.atan2((e - c)[1], (e - c)[0]) - math.atan2(st['up'][1], st['up'][0]))   # 物体转了多少，组件就转多少
        wf = min(NP_MAX * self.w, 0.66 * st['S']) * sc
        u = (k - st['k0']) / 5
        if u < 1:
            c = c - np.array([0, 0.06 * self.h * (1 - ease_out(u))]); wf *= 1 + 0.12 * math.sin(math.pi * u)
        img = st['img'].resize((max(1, int(wf)), max(1, int(wf))), Image.LANCZOS)
        pv = st.get('prev')
        if pv is not None and np.hypot(*(c - pv)) > 45 * self.S: img = _dir_blur(img, (c - pv)[0] * 0.5, (c - pv)[1] * 0.5)
        st['prev'] = c
        paste(top, img, tuple(c), ang, alpha=min(1.0, u * 2 + 0.3))


REGISTRY = {'D8': GroundDecor, 'D9': HeldSurface}
NAMES = {'D8': '地面', 'D9': '手持叶子、卡片'}


# ======================================================================
# 编排复核：渲染同款的「这一镜画不画得出来」
# ======================================================================
def _box_fg(frames, labels):
    """没有逐帧蒙版时的前景：在至多 4 帧里检测人和动物，所有框合成一张（框比真实轮廓大、又是整段的并集，
    所以「这里被挡住」只会判多不会判少）。返回 fg(k) 函数；没装识别环境返回总是 None 的函数（和渲染时没有蒙版一样）。"""
    idx = sorted(set(np.linspace(0, len(frames) - 1, min(4, len(frames))).round().astype(int).tolist()))
    det = _detect([frames[i] for i in idx], labels, conf=0.25)
    if det is None: return lambda k: None
    h, w = frames[0].shape[:2]
    m = np.zeros((h, w), np.float32)
    for objs in det:
        for o in objs:
            b = o['box']; m[int(b[1] * h):int(math.ceil(b[3] * h)), int(b[0] * w):int(math.ceil(b[2] * w))] = 1
    return lambda k: m


def feasible(frames, spec, tpl=None):
    """D8 / D9 在这段素材上画不画得出来，和渲染时 slot_ready 走同一套判断（lyric_place、ground_box、emoji_spot、
    sticker_spots、heart_spot、find_held、text_area）。
      frames：这条轨道 [t0, t1] 时间段里的帧，按时间顺序，RGB uint8，任意分辨率（建议 540×720），张数不限（第一张 = t0；
              D9 用第一张和中间一张找手里的东西，和渲染时第 k0 帧、半段后一帧对应）；
      spec：轨道参数，至少有 id（D8 / D9），可带 mode、text、target、note、t0、t1；
      tpl：模板 template.json（spec 没写 text 时按 t0、t1 取歌词；D8 不写 mode 时有歌词的模板默认印歌词）。
    返回 (能不能画, 原因)。前景（人、动物）没有逐帧蒙版，用检测框代替（偏保守）；D9 排字区没有逐帧抠图，用检测框里同色的
    一块估物体轮廓（比真实轮廓小，偏保守）。没装识别环境时要检测的判断按渲染时的规则处理（D9 判不行，D8 当作没有前景）。"""
    if not frames: return False, '没有帧'
    eid = spec.get('id', 'D8')
    env = dict(tpl=tpl or {})
    t0, t1 = spec.get('t0', 0.0), spec.get('t1', 0.0)
    if eid == 'D8':
        mode = _mode(spec, GROUND_MODES, 'lyric' if env['tpl'].get('lyrics') else 'emoji')
        fg = _box_fg(frames, GroundDecor.NEEDS[0]['fg']['labels'])
        n = len(frames)
        if mode == 'lyric':
            lines = lines_for(env, spec, t0, t1)
            if not lines: return False, '这段没有在唱的歌词'
            placed, why, err = lyric_place(frames[0], lines, _feet(fg, 0, n))
            return (False, err) if err else (True, f"歌词印在{'、'.join(why)}上")
        if mode == 'sticker':
            spots, lying, err = sticker_spots(frames, fg, 0, n)
            return (False, err) if err else (True, f"两张贴纸贴在地面上（{'俯拍' if lying else '平视'}）")
        if mode == 'chalk_heart':
            return (True, '粉笔爱心画在地面空地上') if heart_spot(frames, fg, 0, n) else (False, '画面里认不出地面')
        got = emoji_spot(frames, fg, 0, n)
        return (True, f'emoji 放在{got[2]}') if got else (False, '画面里认不出地面')
    if eid == 'D9':
        mode = _mode(spec, HELD_MODES, 'glow')
        lines = lines_for(env, spec, t0, t1, n=1) if mode == 'glow' else None
        if mode == 'glow' and not lines: return False, '这段没有在唱的歌词'
        sm = _small([frames[0], frames[min(len(frames) - 1, max(1, len(frames) // 2))]])
        obj, why = find_held(*sm)
        if obj is None: return False, why
        name = HELD_ZH.get(obj['label'], obj['label'])
        m0 = _box_mask(sm[0], obj['box'])
        if (m0 > 127).mean() < 0.005: return False, f'{name}抠不出轮廓'
        if mode == 'widget': return True, f'小组件落在手里的{name}上'
        ta = text_area(m0, sm[0], len(lines[0]))
        if ta is None or ta['plan']['c'] < CHAR_MIN_HELD * layers.MW:
            return False, f"手里的{name}上没有够大的空白处，字会小于 {CHAR_MIN_HELD} 画宽"
        return True, f"歌词印在手里的{name}最大的空白处（字高约 {ta['plan']['c'] / layers.MW:.3f} 画宽）"
    return True, f'{eid} 不归这个模块判断'

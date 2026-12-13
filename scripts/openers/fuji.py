"""富士山下（a5_fuji）的开场轨道：A8 3D 微信卡、A8b 产品飞入悬浮、A9 歌曲海报、A10 复古窗口。
关键帧取自原片逐帧测量（逐帧记录/a5_fuji.md §8 和 audit_fuji-poster.md），坐标按原片 1080×1440 记，用时乘 self.S。"""
import math, datetime
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from common import FPS, find_font
import props
from .base import Track, interp_track, paste, _box_center, song_parts


# ======================================================================
# 公共小工具：字体、透视贴图（premultiplied 浮点）、运动模糊、垫在下层
# ======================================================================

def _tt(cands, size):
    """cands: [(字体文件名或通配符, ttc 序号)]，取第一个找得到的。"""
    for n, i in cands:
        try: return ImageFont.truetype(find_font(n), max(1, int(round(size))), index=i)
        except (FileNotFoundError, OSError): continue
    return ImageFont.truetype(find_font(*props.SERIF_EN), max(1, int(round(size))))


LINING = [('Times New Roman.ttf', 0), ('Times.ttc', 0), ('DejaVuSerif.ttf', 0)]
GARAMOND = [('Hoefler Text.ttc', 0), ('EBGaramond*.ttf', 0), ('Times New Roman.ttf', 0), ('Times.ttc', 0), ('DejaVuSerif.ttf', 0)]
SONG_BOLD = [('Songti.ttc', 1), ('NotoSerifCJK*Bold*', 0), ('NotoSerifSC*Bold*', 0), ('NotoSerifCJK*', 0)]
WIDE_SANS = [('Avenir Next.ttc', 7), ('Futura.ttc', 0), ('Helvetica.ttc', 0), ('DejaVuSans.ttf', 0)]
PF_SEMI = [('PingFang.ttc', 11), ('NotoSansCJK*-Bold*', 0), ('NotoSansCJK*', 0), ('wqy-microhei.ttc', 0)]
PF_REG = [('PingFang.ttc', 3), ('NotoSansCJK*-Regular*', 0), ('NotoSansCJK*', 0), ('wqy-microhei.ttc', 0)]


def _cap_font(cands, cap_px):
    """按大写字母实际高度（像素）反算字号。"""
    f = _tt(cands, 200); b = f.getbbox('H', anchor='ls')
    return _tt(cands, 200 * cap_px / max(1, -b[1]))


def _text_top(d, x, top, s, font, fill, align='l'):
    """文字按「大写字母顶端」定位：top 是字母顶的 y。"""
    capt = font.getbbox('H', anchor='ls')[1]
    d.text((x, top - capt), s, font=font, fill=fill, anchor=align + 's')


def _pm(img):
    a = np.asarray(img.convert('RGBA')).astype(np.float32)
    a[..., :3] *= a[..., 3:4] / 255
    return a


def _unpm(a):
    al = a[..., 3:4]
    rgb = np.where(al > 0.5, a[..., :3] * 255 / np.maximum(al, 1e-3), 0)
    return Image.fromarray(np.dstack([rgb, al]).clip(0, 255).astype(np.uint8), 'RGBA')


def _blit(layer, a, xy, alpha=1.0):
    """premultiplied 浮点贴图按左上角 xy 叠到图层上。"""
    if alpha <= 0.01 or a.size == 0: return
    if alpha < 1: a = a * alpha
    x, y = int(round(xy[0])), int(round(xy[1]))
    hh, ww = a.shape[:2]
    bx0, by0, bx1, by1 = max(0, x), max(0, y), min(layer.width, x + ww), min(layer.height, y + hh)
    if bx1 <= bx0 or by1 <= by0: return
    layer.alpha_composite(_unpm(a[by0 - y:by1 - y, bx0 - x:bx1 - x]), (bx0, by0))


def _warp(img, quad):
    """RGBA 贴图按四角（左上、右上、右下、左下）透视变形。返回 (premultiplied 浮点数组, 左上角)。"""
    q = np.float32(quad)
    x0, y0 = np.floor(q.min(0)).astype(int) - 2; x1, y1 = np.ceil(q.max(0)).astype(int) + 2
    tw = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]), 2)
    th = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]), 2)
    if img.width > 1.4 * tw or img.height > 1.4 * th:          # 先缩到接近目标大小，避免大幅缩小时出锯齿
        img = img.resize((max(2, min(img.width, int(tw * 1.2))), max(2, min(img.height, int(th * 1.2)))), Image.LANCZOS)
    src = np.float32([[0, 0], [img.width, 0], [img.width, img.height], [0, img.height]])
    M = cv2.getPerspectiveTransform(src, q - np.float32([x0, y0]))
    out = cv2.warpPerspective(_pm(img), M, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out, (int(x0), int(y0))


def _mblur(a, xy, vx, vy, length):
    """沿速度方向 (vx, vy) 的运动模糊，返回 (新数组, 新左上角)。"""
    L = int(length)
    if L < 3: return a, xy
    a = cv2.copyMakeBorder(a, L, L, L, L, cv2.BORDER_CONSTANT, value=0)
    k = np.zeros((L, L), np.float32); k[L // 2, :] = 1
    ang = math.degrees(math.atan2(-vy, vx))
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D(((L - 1) / 2, (L - 1) / 2), ang, 1.0), (L, L)); k /= max(k.sum(), 1e-6)
    return cv2.filter2D(a, -1, k), (xy[0] - L, xy[1] - L)


def _shadow(layer, a, xy, blur, off, opacity):
    """按贴图形状给图层加一层柔和黑色投影。"""
    p = int(blur * 3)
    al = cv2.copyMakeBorder(a[..., 3], p, p, p, p, cv2.BORDER_CONSTANT, value=0)
    al = cv2.GaussianBlur(al, (0, 0), max(0.5, blur)) * opacity
    sh = np.zeros(al.shape + (4,), np.float32); sh[..., 3] = al
    _blit(layer, sh, (xy[0] - p + off[0], xy[1] - p + off[1]))


def _under(top, lay):
    """把 lay 垫到 top 已经画好的东西下面（产品要在微信卡后面）。"""
    lay.alpha_composite(top); top.paste(lay, (0, 0))


def _scene_p50(fr):
    return float(np.median(cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)))


# ======================================================================
# A8 富士山下：3D 微信通知卡从手机屏幕弹出（两张叠放、呼吸缩放）
# ======================================================================

# 卡片：(帧, 中心 x, 中心 y, 卡面长度)，原片 1080×1440 像素（notes §8.2）
A8_C1 = [(1, 594, 1025, 54), (2, 595, 1013, 75), (3, 595, 991, 121), (4, 596, 968, 166), (5, 601, 941, 294), (6, 607, 915, 408), (7, 614, 898, 507),
         (8, 622, 884, 594), (9, 625, 889, 617), (10, 631, 889, 680), (11, 635, 894, 710), (12, 633, 905, 710), (13, 629, 918, 685), (14, 628, 916, 650),
         (15, 620, 915, 571), (16, 623, 913, 521), (17, 624, 910, 510), (18, 626, 897, 600), (19, 616, 925, 660), (20, 617, 921, 687), (21, 617, 921, 688),
         (22, 616, 926, 668), (23, 619, 918, 638), (24, 620, 916, 603), (25, 619, 919, 571), (26, 620, 917, 550), (27, 621, 917, 533), (28, 622, 913, 528),
         (29, 622, 914, 532), (30, 621, 914, 541), (31, 621, 914, 554), (32, 621, 915, 566)]
A8_C2 = [(17, 590, 830, 40), (18, 595, 815, 160), (19, 600, 802, 300), (20, 606, 768, 417), (21, 615, 734, 522), (22, 623, 722, 610), (23, 627, 719, 637),
         (24, 632, 731, 700), (25, 639, 726, 733), (26, 638, 740, 732), (27, 635, 752, 707), (28, 629, 768, 668), (29, 623, 781, 624), (30, 620, 785, 585),
         (31, 618, 781, 556), (32, 617, 779, 539)]
# 透视：卡面中线倾角（卡 1 上边 17.1°、下边 18.7° → 中线 17.9°；卡 2 上边 13.1° → 中线 14.0°），左右两端竖直，
# 右端高 / 左端高 ≈ 1.26（f11 卡 1：x=350 处高 89px、x=900 处 112px），卡面平均高 0.15L
A8_ANG = (17.9, 14.0)


def _rr_pts(x0, y0, x1, y1, r, n=10):
    """圆角矩形轮廓点（顺时针）。"""
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n); pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _card_img(L, text, face):
    """3D 微信卡（未变形）：背面深灰胶囊从上沿和右端露出来当厚度（右端约 0.016L、上沿约 0.006L，往左逐渐变窄），
    正面平涂中灰 + 右下角柔和亮斑 + 1px 深边，绿色微信图标、「微信／正文／现在」三处字（audit P0 厚度、P2 文字）。"""
    k = 2; Lk = L * k
    hf = 0.15 * Lk; sx, sy = 0.016 * Lk, 0.006 * Lk
    W_, H_ = int(Lk + sx + 4), int(hf + sy + 4)
    im = Image.new('RGBA', (W_, H_), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    r = 0.36 * hf
    front = _rr_pts(1, sy + 1, Lk, sy + hf, r)
    for t, col in zip(np.linspace(0.15, 1, 8), np.linspace(118, 98, 8)):     # 厚度：一份份往右上平移，越远越暗
        pts = [(x + t * sx * (0.1 + 0.9 * x / Lk), y - t * sy * (0.25 + 0.75 * x / Lk)) for x, y in front]
        c = int(col); d.polygon(pts, fill=(c, c + 4, c + 8, 255))
    d.polygon(front, fill=face + (255,))
    # 右下亮斑：中心在右端圆心下方 0.25h，半径约 0.6h，最亮 +18
    fm = Image.new('L', (W_, H_), 0); ImageDraw.Draw(fm).polygon(front, fill=255)
    yy, xx = np.mgrid[0:H_, 0:W_].astype(np.float32)
    spot = np.exp(-(((xx - (Lk - r * 1.1)) ** 2 + (yy - (sy + hf * 0.75)) ** 2) / (2 * (0.33 * hf) ** 2)))
    arr = np.asarray(im).astype(np.float32)
    arr[..., :3] += (18 * spot * (np.asarray(fm) / 255.0))[..., None]
    im = Image.fromarray(arr.clip(0, 255).astype(np.uint8), 'RGBA'); d = ImageDraw.Draw(im)
    d.line(front + [front[0]], fill=(150, 152, 155, 255), width=k)
    s = 0.5 * hf; ix, iy = 0.03 * Lk, sy + 0.16 * hf
    props._wechat_icon(d, ix, iy, s)
    tx = ix + s + 0.03 * Lk
    d.text((tx, sy + 0.3 * hf), '微信', font=_tt(PF_SEMI, 0.19 * hf), fill=(30, 30, 30, 255), anchor='lm')
    d.text((tx, sy + 0.6 * hf), text, font=_tt(PF_REG, 0.18 * hf), fill=(45, 45, 48, 255), anchor='lm')
    d.text((Lk - 0.05 * Lk, sy + 0.4 * hf), '现在', font=_tt(PF_REG, 0.17 * hf), fill=(100, 100, 104, 255), anchor='rm')
    return im.resize((W_ // k, H_ // k), Image.LANCZOS)


def _card_quad(cx, cy, L, ang):
    """卡片的透视四角：左右两端竖直，右端比左端高 26%，中线按 ang 向右下斜（不是整张卡 2D 旋转）。"""
    Ls, hs = L * 1.016, L * 0.156
    hL, hR = 0.885 * hs, 1.115 * hs
    m = math.tan(math.radians(ang))
    xl, xr = cx - Ls / 2, cx + Ls / 2
    yl, yr = cy - m * Ls / 2, cy + m * Ls / 2
    return [(xl, yl - hL / 2), (xr, yr - hR / 2), (xr, yr + hR / 2), (xl, yl + hL / 2)]


PRODUCT_LABELS = ['bottle', 'cup', 'mug', 'can', 'phone', 'book', 'toy', 'flower']      # A8b 产品飞入抠的手持物；A8 卡片要避开它


class WechatCards(Track):
    ORIGIN = 1
    DETECT = {0: ['phone', 'screen', 'cup', 'mug', 'hand']}
    NEEDS = {0: {'product': {'labels': PRODUCT_LABELS}}}

    def __init__(self, spec, env):
        super().__init__(spec, env)
        texts = spec.get('texts') or ['你收到了一条微信消息', '你收到了一条微信消息']
        self.texts = [texts[0], texts[min(1, len(texts) - 1)]]
        self.cards = None
        self.start = (0.0, 0.0); self.rest = (0.0, 0.0)
        self.bright = False

    def slot_ready(self, ctx, rel):
        if rel != 0: return
        # 卡片从哪里长出来：手机/屏幕优先，其次画面下半的手、杯子；都没有就从画面下沿外面弹上来（audit P2）
        ax, ay, src = 0.55 * self.w, 1.03 * self.h, None
        objs = self.found.get(0) or []
        for o in objs:
            cx, cy = _box_center(o['box'], self.w, self.h)
            if o['label'] in ('phone', 'screen') or cy > 0.55 * self.h:
                ax, ay, src = cx, cy, o['label']; break
        sx, sy = 594 * self.S, 1025 * self.S
        self.start = (ax - sx, ay - sy)
        # 停下来的位置：没找到起点物体就是原片位置；找到了就跟过去，但限制在画面中下部，别跑出画面或盖到脸上
        self.rest = (0.0, 0.0) if ay > self.h else (min(max(self.start[0], 0.45 * self.w - 620 * self.S), 0.6 * self.w - 620 * self.S),
                     min(max(self.start[1], 0.58 * self.h - 915 * self.S), 0.7 * self.h - 915 * self.S))
        note = ''
        if src not in ('phone', 'screen'):
            # 原片卡片从手机屏里弹出、压着手机是对的；不是从手机弹出时，停下来不能横压在手里的杯瓶盒正面：
            # 两张卡停稳后整体占原片 (255-990, 660-980) 这块，在画面里挪一挪，挑压住手持物（抠出的物体轮廓、检测到的杯子和手）最少的位置，原位附近优先
            obst = np.zeros((self.h, self.w), np.float32)
            for k in range(min(8, ctx.n - 1), ctx.n, 4):
                m = ctx.mask('product', k)
                if m is not None: obst = np.maximum(obst, (m > 0.5).astype(np.float32))
            for o in objs:
                if o['label'] in ('phone', 'screen'): continue
                b = o['box']; obst[int(b[1] * self.h):int(b[3] * self.h), int(b[0] * self.w):int(b[2] * self.w)] = 1
            if obst.any():
                ii = cv2.integral(obst)
                bx0, bx1, by0, by1 = 255 * self.S, 990 * self.S, 660 * self.S, 980 * self.S
                def cover(d):
                    x0, x1 = int(np.clip(bx0 + d[0], 0, self.w)), int(np.clip(bx1 + d[0], 0, self.w))
                    y0, y1 = int(np.clip(by0 + d[1], 0, self.h)), int(np.clip(by1 + d[1], 0, self.h))
                    return float(ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0])
                cands = [(dx, dy) for dx in np.linspace(-bx0, self.w - bx1, 9) for dy in np.linspace(0.04 * self.h - by0, 0.94 * self.h - by1, 15)]
                base = cover(self.rest)
                self.rest = min(cands + [self.rest], key=lambda d: (round(cover(d) / (0.01 * self.w * self.h)), math.dist(d, self.rest)))
                note = f'，停在少挡手持物的位置（压住手持物 {base / (self.w * self.h):.0%} → {cover(self.rest) / (self.w * self.h):.0%} 画面）'
        print(f"包装 A8 3D 微信卡：从{ {'phone': '手机', 'screen': '屏幕', None: '画面下沿外'}.get(src, src)}弹出{note}", flush=True)
        # 原片是暗室（中位亮度 20-40），中灰卡是全画面最亮的东西；亮场景卡面提亮并加软投影（audit P1）
        self.bright = _scene_p50(ctx.frames[0]) > 90
        face = (226, 228, 230) if self.bright else (192, 195, 197)
        L0 = int(0.72 * self.w)
        self.cards = [_card_img(L0, self.texts[0], face), _card_img(L0, self.texts[1], face)]

    def draw(self, ctx, rel, k, t, top, behind):
        if rel != 0 or self.cards is None: return
        f = self.f_of(t)
        hold = A8_C1[-1][0]
        u = min(1.0, max(0.0, (f - 1) / 7)) ** 0.7               # 前 8 帧从起点移到停留位置
        ox = self.start[0] + (self.rest[0] - self.start[0]) * u; oy = self.start[1] + (self.rest[1] - self.start[1]) * u
        for keys, img, ang in ((A8_C1, self.cards[0], A8_ANG[0]), (A8_C2, self.cards[1], A8_ANG[1])):
            if f < keys[0][0]: continue
            ff = f if f <= hold else hold + 2 * math.sin((f - hold) / 7)        # 原片之后的帧：轻微呼吸
            x, y, L = interp_track([(a, (b, c, e)) for a, b, c, e in keys], ff)
            q = _card_quad(x * self.S + ox, y * self.S + oy, L * self.S, ang)
            a, xy = _warp(img, q)
            if self.bright: _shadow(top, a, xy, 18 * self.S, (8 * self.S, 16 * self.S), 0.35)
            _blit(top, a, xy)


# ======================================================================
# A8b 富士山下：产品飞入悬浮（原片是梅見瓶）：从手机旁一个小点冒出、强 ease-out 放大上升，
# 以底部为支点左右摇摆（不倒翁），最后缩小下沉，切到下一镜后在主体右上方远处再留 2 帧小点
# ======================================================================

# (帧, 瓶盖中心 x, y, 瓶盖宽)，原片 1080×1440（notes §8.2 梅見瓶列）；瓶身宽 ≈ 2.1×瓶盖宽、瓶高 ≈ 5.7×瓶盖宽
A8B = [(1, 705, 812, 5), (2, 706, 795, 12), (3, 699, 641, 35), (4, 697, 559, 50), (5, 694, 484, 66), (6, 691, 415, 79), (7, 689, 354, 90),
       (8, 686, 302, 99), (9, 685, 262, 106), (10, 684, 235, 111), (11, 694, 182, 121), (12, 777, 206, 128), (13, 831, 214, 129), (14, 869, 222, 135),
       (15, 889, 225, 136), (16, 891, 225, 137), (17, 878, 221, 136), (18, 844, 215, 131), (19, 792, 207, 131), (20, 727, 191, 123), (21, 691, 182, 125),
       (22, 678, 178, 125), (23, 685, 180, 125), (24, 712, 186, 119), (25, 764, 202, 126), (26, 808, 210, 131), (27, 821, 212, 129), (28, 817, 219, 127),
       (29, 804, 243, 121), (30, 783, 282, 110), (31, 751, 336, 91), (32, 715, 400, 70)]
A8B_NEXT = {33: 32, 34: 15}            # 切到下一镜：瓶盖宽 32 → 15px，f35 消失


def _bottle_pose(cx, cy, cw):
    """瓶盖中心和瓶盖宽 → (瓶身中心, 倾角)。倾角只在摆到右边时出现（f16 约 +15°），以瓶底为支点。"""
    ang = 15 * max(0.0, min(1.2, (cx - 680) / 210))
    a = math.radians(ang)
    bx, by = cx - 5.35 * cw * math.sin(a), cy + 5.35 * cw * math.cos(a)          # 瓶底中心
    return (bx + 2.85 * cw * math.sin(a), by - 2.85 * cw * math.cos(a)), ang


def _wechat_block(s):
    """3D 微信图标块：绿色圆角方块正面 + 深绿侧面挤出 0.025 倍边长（向右下）。"""
    dep = max(2, int(0.025 * s))
    im = Image.new('RGBA', (s + dep + 2, s + dep + 2), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    for i in range(dep, 0, -1):
        d.rounded_rectangle([i, i, i + s, i + s], radius=s * 0.22, fill=(20, 120, 55, 255))
    props._wechat_icon(d, 0, 0, s)
    return im


class ProductFly(Track):
    ORIGIN = 1
    NEEDS = {0: {'product': {'labels': PRODUCT_LABELS}},
             1: {'subject': {'labels': ['car', 'bus', 'person', 'train', 'tram', 'dog', 'cat']}}}

    def __init__(self, spec, env):
        super().__init__(spec, env)
        self.sprite, self.kind, self.bright = None, None, False
        self.next_pt = (0.62 * self.w, 0.32 * self.h)
        path = spec.get('image') or env['plan'].get('product_image')
        if path:
            try:
                im = Image.open(path).convert('RGBA'); bb = im.getbbox()
                self.sprite, self.kind = (im.crop(bb) if bb else im), 'image'
            except OSError:
                pass

    def _cutout(self, ctx):
        """从第一镜里抠一个手持小物体：在蒙版的连通块里挑完整（不贴画面边）、够大、最清晰的一帧。"""
        W_, H_ = self.w, self.h
        best = None
        for k in range(0, ctx.n, 3):
            m = ctx.mask('product', k)
            if m is None: return None, 0
            b = (m > 0.5).astype(np.uint8)
            nlab, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
            g = cv2.cvtColor(ctx.frames[k], cv2.COLOR_RGB2GRAY)
            for i in range(1, nlab):
                x, y, ww, hh, area = st[i]
                if area < 0.006 * W_ * H_: continue
                edge = x <= 2 or y <= 2 or x + ww >= W_ - 2 or y + hh >= H_ - 2
                cs, _ = cv2.findContours((lab[y:y + hh, x:x + ww] == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                solid = area / max(1.0, cv2.contourArea(cv2.convexHull(max(cs, key=cv2.contourArea))))
                if solid < self.spec.get('min_solidity', 0.975): continue        # 轮廓有缺口（被手、脸挡住一块）就不拿来飞
                sharp = float(cv2.Laplacian(g[y:y + hh, x:x + ww], cv2.CV_32F).var())
                score = area * (sharp + 1) * (0.05 if edge else 1)
                if best is None or score > best[0]: best = (score, k, (lab == i), (x, y, ww, hh))
        if best is None: return None, 0
        _, k, comp, (x, y, ww, hh) = best
        a = cv2.erode(comp.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
        a = cv2.GaussianBlur(a, (0, 0), max(0.8, 1.0 * self.S))                # 边缘羽化约 2px
        p = 4
        x0, y0, x1, y1 = max(0, x - p), max(0, y - p), min(W_, x + ww + p), min(H_, y + hh + p)
        return Image.fromarray(np.dstack([ctx.frames[k][y0:y1, x0:x1], a[y0:y1, x0:x1]]), 'RGBA'), int(comp.sum())

    def _still_held(self, ctx, area):
        """抠出来的手持物在悬浮那段（第一镜后 2/3）还留在画面里吗：一半以上的帧里有不小于抠图一半大的同类物体，就算还在手里。"""
        ks = range(ctx.n // 3, ctx.n)
        hit = 0
        for k in ks:
            m = ctx.mask('product', k)
            if m is None: continue
            nlab, _, st, _ = cv2.connectedComponentsWithStats((m > 0.5).astype(np.uint8), 8)
            hit += any(st[i, cv2.CC_STAT_AREA] >= 0.5 * area for i in range(1, nlab))
        return hit >= 0.5 * len(ks)

    def slot_ready(self, ctx, rel):
        if rel == 0:
            p50 = _scene_p50(ctx.frames[0])
            self.bright = p50 > 90
            if self.sprite is None:
                cut, area = self._cutout(ctx)
                if cut is not None:
                    # 原片的产品是从远处飞进来的，画面里没有第二瓶；手里那件一直还在画面里时，再抠一份飞出来就成了两件并排。
                    # 这时不飞悬浮那段，只留结尾「缩小飞进下一镜远处」的接力，像手里的东西被扔进了下一镜
                    self.sprite, self.kind = cut, ('held' if self._still_held(ctx, area) else 'cutout')
            if self.sprite is None:                     # 没有产品图、也抠不出完整的手持物：飞一个 3D 微信图标块（模板 note 第三档）
                self.sprite, self.kind = _wechat_block(int(0.27 * self.w)), 'icon'
            print(f"包装 A8b 产品飞入：{dict(image='用计划给的产品图', cutout='抠第一镜里完整的手持物', held='手持物一直在画面里，不复制飞入，只在切点后飞进下一镜远处', icon='没有产品图也抠不出完整物体，飞 3D 微信图标块')[self.kind]}", flush=True)
            if self.kind == 'image':
                # 产品图按场景压暗：RGB × 场景中位亮度 / 贴图中位亮度，夹在 0.4-1.0
                arr = np.asarray(self.sprite).astype(np.float32)
                lum = arr[..., :3].mean(-1)[arr[..., 3] > 128]
                r = min(1.0, max(0.4, p50 / max(1.0, float(np.median(lum)) if lum.size else 128)))
                arr[..., :3] *= r
                self.sprite = Image.fromarray(arr.clip(0, 255).astype(np.uint8), 'RGBA')
        elif rel == 1:
            # 下一镜：停在主体右上方远处（原片在的士车顶右上方，主体框 x0+0.83 宽、框顶上方 0.17H）
            m = ctx.mask('subject', 0)
            if m is not None and m.mean() > 0.003:
                ys, xs = np.nonzero(m > 0.5)
                x0, x1, y0 = xs.min(), xs.max(), ys.min()
                self.next_pt = (min(0.9 * self.w, max(0.1 * self.w, x0 + 0.83 * (x1 - x0))), min(0.8 * self.h, max(0.1 * self.h, y0 - 0.17 * self.h)))

    def _pose(self, f):
        """第 f 帧的 (中心 x, y, 尺寸基准 cw, 倾角)，像素。"""
        if f <= 32:
            cx, cy, cw = interp_track([(a, (b, c, e)) for a, b, c, e in A8B], f)
            (px, py), ang = _bottle_pose(cx, cy, cw)
            return px * self.S, py * self.S, cw * self.S, ang
        cw = A8B_NEXT.get(int(round(f)), 0) * self.S
        return self.next_pt[0], self.next_pt[1] + 2.85 * cw - 0.35 * cw, cw, 0.0

    def draw(self, ctx, rel, k, t, top, behind):
        if self.sprite is None: return              # 没有产品图、也抠不出完整的手持物：只留微信通知卡，不飞别的东西
        f = self.f_of(t)
        if self.sprite is None or f < 1 or f > 34.5: return
        if rel == 0 and (f > 32.5 or self.kind == 'held'): return
        if rel == 1 and f < 32.5: return
        px, py, cw, ang = self._pose(f)
        if cw <= 0: return
        sw, sh = self.sprite.size
        # 尺寸：梅見瓶 2.1cw × 5.7cw；其他形状按同样「体量」（面积）换算，宽不超过 2.2cw、高不超过 5.7cw
        sc = min(3.46 * cw / math.sqrt(sw * sh), 2.2 * cw / sw, 5.7 * cw / sh)
        im = self.sprite.resize((max(1, int(sw * sc)), max(1, int(sh * sc))), Image.LANCZOS)
        if ang: im = im.rotate(-ang, resample=Image.BICUBIC, expand=True)
        a = _pm(im); xy = (px - im.width / 2, py - im.height / 2)
        if 1.5 < f <= 32:
            qx, qy, _, _ = self._pose(f - 1)
            vx, vy = px - qx, py - qy; dd = math.hypot(vx, vy)
            if dd > 25 * self.S: a, xy = _mblur(a, xy, vx, vy, 0.5 * dd)          # 快速的帧加运动模糊
        lay = Image.new('RGBA', top.size, (0, 0, 0, 0))
        if self.bright: _shadow(lay, a, xy, 25 * self.S, (20 * self.S, 30 * self.S), 0.25)
        _blit(lay, a, xy)
        _under(top, lay)                                                         # 产品在微信卡后面


# ======================================================================
# A9 富士山下：歌曲海报版式（大字歌名、英文副标、三栏杂志信息栏），上下黑边合拢成横窗，整镜数码推近，主体冲出画框；
# 切点前 5 帧窗口里先换下一镜并撑开（转场 B9），海报和主体抠像盖在下一镜上 10 帧淡出
# ======================================================================

A9_FADE_IN = [(0, .01), (1, .05), (2, .13), (3, .16), (4, .22), (5, .30), (6, .34), (7, .40), (8, .45), (9, .51), (10, .58), (11, .63),
              (12, .67), (13, .72), (14, .77), (15, .82), (16, .87), (17, .92), (18, .96), (19, 1.0)]          # 原片 f34-f53（轨道帧 = 原片帧 - 34）
A9_FADE_OUT = [(26, 1.0), (27, .94), (28, .82), (29, .70), (30, .61), (31, .50), (32, .36), (33, .23), (34, .13), (35, .06), (36, 0.0)]  # 海报字 f60-f70
# 主体抠像比海报字退得快：切点 f65 前就基本退完，下一镜第 1 帧只剩 0.03（原片 f59-f66 车头格栅、挡风玻璃逐帧和 f59 做亮度回归实测）
A9_CUT_OUT = [(25, 1.0), (26, .92), (27, .72), (28, .55), (29, .36), (30, .20), (31, .03), (32, 0.0)]
A9_BAR_TOP = [(13, 65), (14, 144), (15, 232), (16, 320), (17, 404), (18, 476), (19, 509), (25, 509), (26, 463), (27, 369), (28, 277), (29, 185), (30, 92)]
A9_BAR_BOT = [(13, 1380), (14, 1309), (15, 1230), (16, 1149), (17, 1075), (18, 1009), (19, 980), (25, 980), (26, 1063), (27, 1105), (28, 1189), (29, 1273), (30, 1356)]
A9_ZOOM = [(0, 1.0), (12, 1.03), (13, 1.08), (16, 1.19), (19, 1.23), (22, 1.31), (25, 1.38), (28, 1.41)]   # 收框时整镜数码推近（f47-f62）
RED = (172, 22, 56)            # 细字抗锯齿后实测峰值 (155,19,53)，按笔画中心取亮一点
RED_BAR = (164, 28, 63)


def _aff3(A): return np.vstack([np.asarray(A, np.float64)[:2], [0, 0, 1]])


POSTER_TOP, POSTER_BOT = 0.235, 0.78      # 歌名海报：标题下沿、信息栏上沿（画高比例），主体出框不许越过


class SongPoster(Track):
    NEEDS = {0: {'subject': {'labels': ['car', 'bus', 'person', 'train', 'tram', 'dog', 'cat']}}}

    def __init__(self, spec, env):
        super().__init__(spec, env)
        title, artist = song_parts(env['tpl'], env['plan'])
        name = env['plan'].get('name') or 'ODD'
        hk = env['plan'].get('hook') or {}
        artist_en = spec.get('artist_en') or hk.get('artist_en') or (artist.upper() if artist.isascii() else name.upper())
        sub = spec.get('subtitle') or f'{name.upper()} UNDER THE MOUNTAIN'
        lyrics = spec.get('lyrics_en') or [l[2] for l in env['tpl'].get('lyrics', [])[:6]] or [title]
        album = spec.get('album') or f'{name.upper()} MOMENT...?'
        year = str(spec.get('year') or datetime.date.today().year)
        S, W_, H_ = self.S, self.w, self.h
        P = lambda v: v * S
        lw = max(1, int(round(S)))
        lay = Image.new('RGBA', (W_, H_), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
        # 标题：Songti SC Bold 不描边，墨迹宽 0.63W，墨迹顶 y=147（原片 f57 外框 x 198-875、y 147-304）
        tf = _tt(SONG_BOLD, 174 * S)
        bb = tf.getbbox(title, anchor='ls')
        tf = _tt(SONG_BOLD, 174 * S * 0.63 * W_ / max(1, bb[2] - bb[0])); bb = tf.getbbox(title, anchor='ls')
        d.text((W_ / 2 - (bb[0] + bb[2]) / 2, P(147) - bb[1]), title, font=tf, fill=(166, 8, 33, 255), anchor='ls')
        # 标题下 1px 暗红细线 + 全大写细无衬线副标题，字距撑满 x 215-864
        d.line([(P(216), P(324)), (P(518), P(324))], fill=(100, 15, 35, 255), width=lw)        # 细线中间断开约 60px（原片 f57）
        d.line([(P(578), P(324)), (P(864), P(324))], fill=(100, 15, 35, 255), width=lw)
        sf = _cap_font(WIDE_SANS, P(12))
        adv = [sf.getlength(c) for c in sub]
        gap = (P(649) - sum(adv)) / max(1, len(sub) - 1)
        x = P(215)
        for c, a_ in zip(sub, adv):
            _text_top(d, x, P(338), c, sf, (153, 153, 152, 255)); x += a_ + gap
        # 底部三栏信息栏（原片 f57 实测）
        ef = _cap_font(GARAMOND, P(29))
        parts = artist_en.split()
        lines = [' '.join(parts[:len(parts) // 2]), ' '.join(parts[len(parts) // 2:])] if len(parts) > 1 else parts[:1]
        for i, l in enumerate(lines):
            _text_top(d, P(163), P(1126 + 43 * i), l, ef, (236, 236, 234, 255))
        d.rectangle([P(162), P(1220), P(183), P(1223)], fill=RED_BAR + (255,))
        rf = _cap_font(GARAMOND, P(13))
        _text_top(d, P(163), P(1244), 'A SONG', rf, RED + (255,))
        _text_top(d, P(163), P(1269), f'BY {artist_en}', rf, RED + (255,))
        for xx in (383, 700):
            d.line([(P(xx), P(1123)), (P(xx), P(1283))], fill=(103, 103, 103, 255), width=lw)
        mf = _cap_font(GARAMOND, P(14))
        for i, l in enumerate(lyrics[:6]):
            _text_top(d, P(455), P(1124 + 26.5 * i), l, mf, (192, 192, 192, 255))
        # 右栏：红色线框地球、FROM THE ALBUM、专辑名、红短横、年份，中轴 x=837
        gx0, gy0, gx1, gy1 = P(788), P(1120), P(885), P(1167)
        gw = max(1, int(round(2 * S))); GR = (150, 18, 52, 255)
        d.ellipse([gx0, gy0, gx1, gy1], outline=GR, width=gw)
        gcx, gcy, grx, gry = (gx0 + gx1) / 2, (gy0 + gy1) / 2, (gx1 - gx0) / 2, (gy1 - gy0) / 2
        for fy in (-0.5, 0, 0.5):
            hx = grx * math.sqrt(1 - fy * fy)
            d.line([(gcx - hx, gcy + fy * gry), (gcx + hx, gcy + fy * gry)], fill=GR, width=gw)
        for fx in (0.35, 0.7):
            d.ellipse([gcx - grx * fx, gy0, gcx + grx * fx, gy1], outline=GR, width=gw)
        d.line([(gcx, gy0), (gcx, gy1)], fill=GR, width=gw)
        _text_top(d, P(837), P(1196), 'FROM THE ALBUM', _cap_font(GARAMOND, P(10)), RED + (255,), 'm')
        _text_top(d, P(837), P(1221), album, _cap_font(GARAMOND, P(12)), (215, 215, 215, 255), 'm')
        d.rectangle([P(828), P(1255), P(845), P(1257)], fill=RED_BAR + (255,))
        _text_top(d, P(837), P(1278), year, _cap_font(LINING, P(11)), RED + (255,), 'm')                  # 年份是等高数字
        d.line([(P(152), P(1338)), (P(930), P(1338))], fill=(91, 13, 35, 255), width=lw)
        self.text = lay
        self.src, self.last_cut, self.n0 = None, None, 0
        self.ctx0, self.raw_last = None, None

    def _cut(self, ctx, k, band=None):
        """主体抠像（RGBA 整幅）；band 给出时只要伸到黑边上的那部分。"""
        m = ctx.mask('subject', k)
        if m is None or m.mean() <= 0.003: return None
        if band is not None: m = m * band
        a = (m * 255).astype(np.uint8)
        if not a.any(): return None
        return Image.fromarray(np.dstack([self.src[k], a]), 'RGBA')

    def slot_ready(self, ctx, rel):
        if rel != 0: return
        # 收框时整镜数码推近（原片 1.08→1.41），中心取主体质心。推近终值受约束：用这一镜最后一帧的主体框（车在开近，最后最大），
        # 推完后主体框顶不高过标题下沿（0.235H）、框底不低过信息栏上沿（0.78H），保证标题和信息栏全程完整；最多推到原片的 1.41
        m = ctx.mask('subject', ctx.n - 1)
        W_, H_ = self.w, self.h
        cx, cy, gain = W_ / 2, H_ / 2, 1.0
        if m is not None and m.mean() > 0.003:
            ys, xs = np.nonzero(m > 0.5)
            cx, cy = float(xs.mean()), float(ys.mean())
            z_track = interp_track(A9_ZOOM, ctx.n - 2)
            top, bot = float(ys.min()), float(ys.max())
            z_ok = min(z_track, (cy - POSTER_TOP * H_) / max(1.0, cy - top), (POSTER_BOT * H_ - cy) / max(1.0, bot - cy))
            gain = float(np.clip((z_ok - 1) / max(1e-3, z_track - 1), 0.0, 1.0))
        mats = ctx.mats if ctx.mats is not None else [np.float64([[1, 0, 0], [0, 1, 0]])] * ctx.n
        new_m = []
        for k in range(ctx.n):
            z = 1 + (interp_track(A9_ZOOM, k - 1) - 1) * gain
            Z = np.float64([[z, 0, cx * (1 - z)], [0, z, cy * (1 - z)]])
            if z > 1.0005:
                ctx.frames[k] = cv2.warpAffine(ctx.frames[k], Z, (W_, H_), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
            new_m.append((_aff3(Z) @ _aff3(mats[min(k, len(mats) - 1)]))[:2])
        ctx.mats = new_m                                                          # 蒙版跟着推近一起变
        self.src = list(ctx.frames)                                               # 转场 B9 会改掉最后 5 帧，抠像要用原画面
        self.n0 = ctx.n
        self.ctx0, self.raw_last = ctx, ctx.frames[-1].copy()                    # 带进下一镜的抠像等这一镜所有轨道画完再做（见 _make_last_cut）
        self.last_cut = None

    def _make_last_cut(self):
        """带进下一镜的主体抠像：取这一镜最后一帧，把别的轨道只属于这一镜的包装（D2 挡风玻璃眼睛等，登记在 ctx.unpainted）换回原画面再抠。
        A9 先跑时 raw_last 是包装画上去之前复制的；包装先画、A9 后推近时，按登记时和现在的运镜矩阵之差把原画面小块变换过去。"""
        ctx, k = self.ctx0, self.n0 - 1
        img = self.raw_last.copy()
        W_, H_ = self.w, self.h
        for e in (getattr(ctx, 'unpainted', None) or {}).get(k, []):
            x0, y0, x1, y1 = e['box']
            clean = np.zeros((H_, W_, 3), np.uint8); clean[y0:y1, x0:x1] = e['clean']
            m = np.zeros((H_, W_), np.float32); m[y0:y1, x0:x1] = e['mask']
            cur = ctx.mats[min(k, len(ctx.mats) - 1)] if ctx.mats is not None else None
            if cur is not None or e['mat'] is not None:
                Z = _aff3(cur if cur is not None else np.eye(3)) @ np.linalg.inv(_aff3(e['mat'] if e['mat'] is not None else np.eye(3)))
                if not np.allclose(Z, np.eye(3), atol=1e-4):
                    clean = cv2.warpAffine(clean, Z[:2], (W_, H_), flags=cv2.INTER_LINEAR)
                    m = cv2.warpAffine(m, Z[:2], (W_, H_), flags=cv2.INTER_LINEAR)
            m = cv2.GaussianBlur(cv2.dilate(m, np.ones((3, 3), np.uint8)), (0, 0), 1.0).clip(0, 1)[..., None]
            img = (img * (1 - m) + clean * m).clip(0, 255).astype(np.uint8)
        src_k, self.src[k] = self.src[k], img
        self.last_cut = self._cut(ctx, k)
        self.src[k] = src_k
        self.ctx0 = None

    def draw(self, ctx, rel, k, t, top, behind):
        f = self.f_of(t)
        W_, H_ = self.w, self.h
        a = interp_track(A9_FADE_IN, f) if f < 26 else interp_track(A9_FADE_OUT, f)
        if rel == 0:
            if f >= 13:
                y0, y1 = interp_track(A9_BAR_TOP, f) * self.S, interp_track(A9_BAR_BOT, f) * self.S
                bars = Image.new('RGBA', (W_, H_), (0, 0, 0, 0)); d = ImageDraw.Draw(bars)
                d.rectangle([0, 0, W_, int(y0)], fill=(0, 0, 0, 255)); d.rectangle([0, int(y1), W_, H_], fill=(0, 0, 0, 255))
                top.alpha_composite(bars)
            if a > 0: paste(top, self.text, (W_ / 2, H_ / 2), 0, alpha=a)       # 字在主体下面：的士灯牌会挡住副标题
            if self.src is None or k >= len(self.src): return
            if f >= 26:
                band = np.zeros((H_, W_), np.float32); band[int(POSTER_TOP * H_):] = 1
                cut = self._cut(ctx, k, cv2.GaussianBlur(band, (0, 0), 2 * self.S))   # 切点前 5 帧：整个主体盖在下一镜上，比海报字退得快；不越过标题下沿
                ca = interp_track(A9_CUT_OUT, f)
                if cut is not None and ca > 0.01: paste(top, cut, (W_ / 2, H_ / 2), 0, alpha=ca)
            elif f >= 13:
                # 主体冲出画框：标题下沿到信息栏上沿之间整只主体盖回（伸到黑边上的部分 + 窗内压住副标），羽化 2px 免得窗口边上出暗缝
                band = np.zeros((H_, W_), np.float32)
                band[int(POSTER_TOP * H_):int(POSTER_BOT * H_)] = 1
                band = cv2.GaussianBlur(band, (0, 0), 2 * self.S)
                cut = self._cut(ctx, k, band)
                if cut is not None: top.alpha_composite(cut)
        else:
            if self.ctx0 is not None: self._make_last_cut()
            if a > 0.01: paste(top, self.text, (W_ / 2, H_ / 2), 0, alpha=a)
            ca = interp_track(A9_CUT_OUT, f)
            if self.last_cut is not None and ca > 0.01: paste(top, self.last_cut, (W_ / 2, H_ / 2), 0, alpha=ca)


# ======================================================================
# A10 富士山下：复古窗口 → 整窗闪白 → 像素鼠标点关闭键（这一帧切镜）→ 窗口绕竖轴翻转缩小、翻到背面飘浮 → 再翻成薄片被下一镜的物体吸进去
# ======================================================================

# 5×7 点阵字模（标题栏和状态栏的 LCD 字）
_DOT = {
    'A': '01110 10001 10001 11111 10001 10001 10001', 'B': '11110 10001 10001 11110 10001 10001 11110',
    'C': '01110 10001 10000 10000 10000 10001 01110', 'D': '11100 10010 10001 10001 10001 10010 11100',
    'E': '11111 10000 10000 11110 10000 10000 11111', 'F': '11111 10000 10000 11110 10000 10000 10000',
    'G': '01110 10001 10000 10111 10001 10001 01111', 'H': '10001 10001 10001 11111 10001 10001 10001',
    'I': '01110 00100 00100 00100 00100 00100 01110', 'J': '00111 00010 00010 00010 00010 10010 01100',
    'K': '10001 10010 10100 11000 10100 10010 10001', 'L': '10000 10000 10000 10000 10000 10000 11111',
    'M': '10001 11011 10101 10101 10001 10001 10001', 'N': '10001 10001 11001 10101 10011 10001 10001',
    'O': '01110 10001 10001 10001 10001 10001 01110', 'P': '11110 10001 10001 11110 10000 10000 10000',
    'Q': '01110 10001 10001 10001 10101 10010 01101', 'R': '11110 10001 10001 11110 10100 10010 10001',
    'S': '01111 10000 10000 01110 00001 00001 11110', 'T': '11111 00100 00100 00100 00100 00100 00100',
    'U': '10001 10001 10001 10001 10001 10001 01110', 'V': '10001 10001 10001 10001 10001 01010 00100',
    'W': '10001 10001 10001 10101 10101 10101 01010', 'X': '10001 10001 01010 00100 01010 10001 10001',
    'Y': '10001 10001 01010 00100 00100 00100 00100', 'Z': '11111 00001 00010 00100 01000 10000 11111',
    '0': '01110 10001 10011 10101 11001 10001 01110', '1': '00100 01100 00100 00100 00100 00100 01110',
    '2': '01110 10001 00001 00010 00100 01000 11111', '3': '11111 00010 00100 00010 00001 10001 01110',
    '4': '00010 00110 01010 10010 11111 00010 00010', '5': '11111 10000 11110 00001 00001 10001 01110',
    '6': '00110 01000 10000 11110 10001 10001 01110', '7': '11111 00001 00010 00100 01000 01000 01000',
    '8': '01110 10001 10001 01110 10001 10001 01110', '9': '01110 10001 10001 01111 00001 00010 01100',
    ':': '00000 01100 01100 00000 01100 01100 00000', '/': '00000 00001 00010 00100 01000 10000 00000',
    '.': '00000 00000 00000 00000 00000 01100 01100', '_': '00000 00000 00000 00000 00000 00000 11111',
    '-': '00000 00000 00000 11111 00000 00000 00000', '?': '01110 10001 00001 00010 00100 00000 00100',
    "'": '01100 00100 01000 00000 00000 00000 00000', ' ': '00000 00000 00000 00000 00000 00000 00000'}


def _dot_text(d, x, cy, s, cap, fill):
    """点阵字：竖向点距 = 字高/7，横向点距窄一点（0.88），方块横向加宽成粗笔画（原片 f79 字宽约 16.5px/字）；cy 是字的竖向中心。"""
    p = cap / 7; px = p * 0.88; q = p * 0.9; qx = px * 1.2; y0 = cy - cap / 2
    for ch in s.upper():
        g = _DOT.get(ch, _DOT[' ']).split()
        for r, row in enumerate(g):
            for c, v in enumerate(row):
                if v == '1': d.rectangle([x + c * px, y0 + r * p, x + c * px + qx, y0 + r * p + q], fill=fill)
        x += 6 * px
    return x


# 窗口外框（原片 f70）x 140-942、y 200-1242；以下是窗口内局部坐标（原片像素）
WIN = (140, 200, 942, 1242)
WIN_CONTENT = (9, 70, 793, 968)
WIN_CLOSE = (753.5, 37.5)
CUR_PATH = [(263, 1048), (379, 922), (493, 798), (606, 671), (723, 547), (835, 419), (949, 294)]   # f73-f79 大箭头中心


def _win_chrome(S, title, status):
    """复古窗口外壳（内容区透明），按原片 f70-f92 实测：细浅灰偏青边框由外到内渐暗、内侧深色细线；
    纯色深海军蓝标题栏 + 白色线稿图标 + 点阵字标题 + 三个细线按钮；底部两格凹陷状态栏（左格海军蓝点阵字、右格 5 条斜纹手柄）。"""
    k = 2; P = lambda v: v * S * k
    W_, H_ = int(round(802 * S * k)), int(round(1042 * S * k))
    im = Image.new('RGBA', (W_, H_), (176, 187, 186, 255)); d = ImageDraw.Draw(im)
    for i, c in enumerate([(205, 212, 212), (176, 187, 186), (168, 179, 178), (156, 166, 165), (136, 146, 145), (118, 128, 126), (102, 112, 109)]):
        d.rectangle([P(i), P(i), W_ - 1 - P(i), H_ - 1 - P(i)], outline=c + (255,), width=max(1, int(P(1))))
    d.rectangle([P(7), P(7), W_ - 1 - P(7), H_ - 1 - P(7)], fill=(176, 187, 186, 255))
    # 标题栏 y 10-65
    d.rectangle([P(7), P(9), P(795), P(66)], fill=(12, 20, 18, 255))
    d.rectangle([P(7), P(10), P(795), P(65)], fill=(18, 22, 53, 255))
    lw = max(1, int(P(2)))
    wc = (235, 238, 245, 255)
    d.line([(P(31), P(25)), (P(64), P(25))], fill=wc, width=lw); d.line([(P(31), P(50)), (P(64), P(50))], fill=wc, width=lw)
    d.line([(P(31), P(25)), (P(64), P(50))], fill=wc, width=lw); d.line([(P(64), P(25)), (P(31), P(50))], fill=wc, width=lw)
    d.line([(P(55), P(37)), (P(70), P(46))], fill=wc, width=lw)
    _dot_text(d, P(92), P(37.5), title, P(22), (190, 195, 210, 255))
    for bx, g in ((636, '_'), (684, 'o'), (732, 'x')):
        x0, y0, x1, y1 = P(bx), P(20), P(bx + 43), P(55)
        d.rectangle([x0, y0, x1, y1], fill=(198, 202, 202, 255))
        d.line([(x0, y0), (x1, y0)], fill=(240, 243, 243, 255), width=lw); d.line([(x0, y0), (x0, y1)], fill=(240, 243, 243, 255), width=lw)
        d.line([(x0, y1), (x1, y1)], fill=(60, 66, 66, 255), width=lw); d.line([(x1, y0), (x1, y1)], fill=(60, 66, 66, 255), width=lw)
        if g == '_': d.line([(x0 + P(13), P(46)), (x0 + P(27), P(46))], fill=(10, 10, 10, 255), width=lw)
        elif g == 'o': d.rectangle([x0 + P(12), P(27), x0 + P(31), P(48)], outline=(10, 10, 10, 255), width=lw)
        else:
            d.line([(x0 + P(13), P(27)), (x0 + P(30), P(48))], fill=(10, 10, 10, 255), width=lw)
            d.line([(x0 + P(30), P(27)), (x0 + P(13), P(48))], fill=(10, 10, 10, 255), width=lw)
    # 内容区：深色细线围一圈，内部透明
    cx0, cy0, cx1, cy1 = WIN_CONTENT
    d.rectangle([P(cx0 - 2), P(cy0 - 2), P(cx1 + 2), P(cy1 + 2)], fill=(12, 20, 18, 255))
    d.rectangle([P(cx0), P(cy0), P(cx1), P(cy1)], fill=(0, 0, 0, 0))
    # 状态栏 y 975-1032：左格 x 7-582、右格 587-795，凹陷（上左深、下右亮）
    for x0, x1 in ((7, 582), (587, 795)):
        d.rectangle([P(x0), P(975), P(x1), P(1032)], fill=(196, 201, 201, 255))
        d.line([(P(x0), P(975)), (P(x1), P(975))], fill=(84, 92, 92, 255), width=lw); d.line([(P(x0), P(975)), (P(x0), P(1032))], fill=(84, 92, 92, 255), width=lw)
        d.line([(P(x0), P(1032)), (P(x1), P(1032))], fill=(244, 246, 246, 255), width=lw); d.line([(P(x1), P(975)), (P(x1), P(1032))], fill=(244, 246, 246, 255), width=lw)
    _dot_text(d, P(30), P(1003.5), status, P(22), (30, 30, 110, 255))
    for i in range(5):
        o = 12 + 9 * i
        d.line([(P(792 - o), P(1029)), (P(792), P(1029 - o))], fill=(110, 118, 118, 255), width=max(1, int(P(1.5))))
    return im.resize((int(round(802 * S)), int(round(1042 * S))), Image.LANCZOS)


# 经典 Windows 像素箭头（11×17 格，1=黑边 2=白填充）
_ARROW = ['1', '11', '121', '1221', '12221', '122221', '1222221', '12222221', '122222221', '1222222221', '12222211111',
          '1221221', '12101221', '11001221', '100001221', '000001221', '0000011']


def _pixel_arrow(cell):
    """像素箭头：格子清晰，白填充黑边，右下 1 格偏移的 50% 黑色投影。返回 (RGBA, 箭尖在图里的位置)。"""
    c = max(1, int(round(cell)))
    W_, H_ = 13 * c, 20 * c
    im = Image.new('RGBA', (W_, H_), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    for dx, dy, col in ((c, c, (0, 0, 0, 128)), (0, 0, None)):
        for r, row in enumerate(_ARROW):
            for q, v in enumerate(row):
                if v in '12':
                    fill = col or ((10, 10, 10, 255) if v == '1' else (255, 255, 255, 255))
                    d.rectangle([q * c + dx, r * c + dy, q * c + dx + c - 1, r * c + dy + c - 1], fill=fill)
    return im


def _flip_quad(cx, cy, w, h, ang, roll=0.0, persp=0.2):
    """窗口绕竖轴转 ang 度的透视四角（近的一边高、远的一边矮；过 90° 自然看到背面、左右镜像），再整体平面转 roll 度。"""
    a, r = math.radians(ang), math.radians(roll)
    out = []
    for x, y in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
        p = 1 / (1 + persp * (x / (w / 2)) * math.sin(a))
        px, py = x * math.cos(a) * p, y * p
        out.append((cx + px * math.cos(r) - py * math.sin(r), cy + px * math.sin(r) + py * math.cos(r)))
    return out


# 切镜后的窗口：(绕竖轴角度, 缩放, 中心 x, y（原片 1080×1440）, 平面转角, 暖光, 是否靠近吸入点)；
# 取自原片 f80-f92：f80 不动（点击）、f81-f84 转到几乎侧面（f84 宽约 0.15W ≈ 78°）、f85-f86 翻到背面缩小、f87-f90 飘浮、f91-f92 再翻成薄片飞向物体
A10_SEQ = [(0, 1.00, 541, 721, 0, 0, 0), (8, 1.00, 535, 721, 0, 0, 0), (20, 0.97, 529, 749, 0, 0, 0), (45, 0.93, 502, 720, 0, 0.6, 0),
           (78, 0.85, 540, 720, 0, 1.0, 0), (135, 0.76, 556, 756, 0, 0.6, 0.5), (196, 0.60, 562, 713, 0, 0, 1), (186, 0.56, 535, 655, -2, 0, 1),
           (176, 0.52, 518, 626, -3, 0, 1), (183, 0.51, 518, 619, 2, 0, 1), (178, 0.45, 513, 641, 8, 0, 1), (230, 0.44, 540, 763, 12, 0.3, 1),
           (268, 0.35, 540, 828, 15, 0.8, 1)]
A10_TARGET = (540, 835)                 # 原片 f93 吸入点（螺母头顶）


class RetroWindow(Track):
    NEEDS = {1: {'subject': {'labels': ['person', 'cup', 'bottle', 'toy', 'dog', 'cat', 'car', 'flower']}}}

    def __init__(self, spec, env):
        super().__init__(spec, env)
        plan = env['plan']
        dt = plan.get('date') or plan.get('shot_date')
        try: dt = datetime.date.fromisoformat(str(dt)[:10])
        except (TypeError, ValueError): dt = datetime.date.today()
        title = spec.get('title') or f"C:/FILE  {dt.strftime('%d.%m.%Y')}"
        status = spec.get('status') or 'MY VLOGGING LIFE'
        self.chrome = _win_chrome(self.S, title, status)
        self.big = _pixel_arrow(7 * self.S)                       # 大箭头外框约 100×105px，左转约 20°（原片 f76）
        self.small = _pixel_arrow(30 * self.S / 12)               # 右下角静止的小箭头约 30×46px
        self.state = {}

    def _window(self, fr, flash=0.0):
        """当前帧窗口贴图：窗内画面打马赛克（块约 12px）再轻微模糊，盖上外壳；flash 是整窗闪白比例。"""
        S = self.S
        x0, y0 = WIN[0] * S, WIN[1] * S
        cx0, cy0, cx1, cy1 = [int(round(v * S)) for v in WIN_CONTENT]
        img = Image.new('RGBA', self.chrome.size, (0, 0, 0, 255))
        c = fr[int(y0) + cy0:int(y0) + cy1, int(x0) + cx0:int(x0) + cx1]
        if c.size:
            bw = max(3, int(8 * S))
            sm = cv2.resize(c, (max(1, c.shape[1] // bw), max(1, c.shape[0] // bw)), interpolation=cv2.INTER_AREA)
            c = cv2.GaussianBlur(cv2.resize(sm, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_NEAREST), (0, 0), 1.6 * S)
            img.paste(Image.fromarray(c), (cx0, cy0))
        img.alpha_composite(self.chrome)
        if flash > 0:
            arr = np.asarray(img).astype(np.float32); arr[..., :3] = arr[..., :3] * (1 - flash) + 255 * flash
            img = Image.fromarray(arr.clip(0, 255).astype(np.uint8), 'RGBA')
        return img

    def slot_ready(self, ctx, rel):
        if rel != 1: return
        # 吸入点：主体上沿（窗口钻进物体时下半截被物体挡住）；主体顶到画面上沿时取主体框上部 30% 处
        st = self.state
        st['target'] = (A10_TARGET[0] * self.S, A10_TARGET[1] * self.S); st['occlude'] = False
        m = ctx.mask('subject', min(13, ctx.n - 1))
        if m is not None and m.mean() > 0.003:
            ys, xs = np.nonzero(m > 0.5)
            tx = float(np.median(xs))
            col = np.nonzero(m[:, int(tx)] > 0.5)[0]
            if col.size and col.min() > 0.15 * self.h:
                st['target'] = (tx, float(col.min()) + 0.01 * self.h); st['occlude'] = True
            else:                                                           # 主体太大（雕像、整个人）：吸入点取主体横向中线、原片高度
                st['target'] = (min(0.7 * self.w, max(0.3 * self.w, tx)), A10_TARGET[1] * self.S)
        st['mask'] = m

    def _cursor(self, top, big, center, s=1.0):
        im = self.big if big else self.small
        if s != 1: im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.NEAREST)
        paste(top, im, center, -20 if big else 0)

    def draw(self, ctx, rel, k, t, top, behind):
        st, S = self.state, self.S
        wc = ((WIN[0] + WIN[2]) / 2 * S, (WIN[1] + WIN[3]) / 2 * S)
        small_at = (926 * S, 1311 * S)
        if rel == 0:
            f = int(round(self.f_of(t)))                                  # 轨道帧 0 = 原片 f70
            img = self._window(ctx.frames[k], [0.3, 0.6, 1.0][f] if f < 3 else 0.0)
            st['last_img'] = img
            paste(top, img, wc)
            self._cursor(top, False, small_at)
            if 3 <= f <= 9:
                x, y = CUR_PATH[f - 3]; self._cursor(top, True, (x * S, y * S))
            return
        if 'last_img' not in st: return
        img = st['last_img']; W_, H_ = img.size
        tx, ty = st.get('target', (A10_TARGET[0] * S, A10_TARGET[1] * S))
        # 飘浮和飞向物体的路线跟着吸入点平移，但幅度限制住，窗口始终留在画面中部
        dx = min(0.12 * self.w, max(-0.12 * self.w, tx - A10_TARGET[0] * S))
        dy = min(0.08 * self.h, max(-0.1 * self.h, ty - A10_TARGET[1] * S))
        if k < 2: self._cursor(top, False, small_at)
        if k < len(A10_SEQ):
            ang, s, x, y, roll, glow, near = A10_SEQ[k]
            pos = (x * S + dx * near, y * S + dy * near)
            if k == 0:
                paste(top, img, wc)
                cx_, cy_ = (WIN[0] + WIN_CLOSE[0]) * S, (WIN[1] + WIN_CLOSE[1]) * S
                self._cursor(top, True, (cx_ + 66 * 0.62 * S, cy_ + 50 * 0.62 * S), 0.62)   # 点击：箭尖停在关闭键上、箭头缩到约 56px
                return
            im = img
            if glow:                                                            # 窗内泛暖橙：screen 叠加
                arr = np.asarray(im).astype(np.float32) / 255
                c = np.array((255, 170, 110), np.float32) / 255 * 0.75 * glow
                arr[..., :3] = 1 - (1 - arr[..., :3]) * (1 - c)
                im = Image.fromarray((arr * 255).clip(0, 255).astype(np.uint8), 'RGBA')
            q = _flip_quad(pos[0], pos[1], W_ * s, H_ * s, ang, roll)
            a, xy = _warp(im, q)
            dang = abs(ang - A10_SEQ[k - 1][0])
            blur = min(35 * S, dang / 90 * 0.12 * self.w) if glow else min(8 * S, dang / 90 * 0.04 * self.w)
            blur = min(blur, 0.5 * (max(p[0] for p in q) - min(p[0] for p in q)))   # 侧面薄片不糊没（f84 仍看得清窗内）
            if blur >= 3: a, xy = _mblur(a, xy, 1.0, 0.0, blur)                # 翻得最快的几帧（f83-f85、f91-f92）横向强运动模糊，其余只带一点
            _blit(top, a, xy)
            if abs(math.sin(math.radians(ang))) >= 0.64: self._edge_light(top, q)
        elif k == len(A10_SEQ):
            self._spark(top, tx, ty)
        elif k == len(A10_SEQ) + 1:
            # 吸进去后残留的小窗口（宽约 100px），下半截被物体挡住
            s = 100 * S / W_
            th = img.resize((max(1, int(W_ * s)), max(1, int(H_ * s))), Image.LANCZOS)
            lay = Image.new('RGBA', top.size, (0, 0, 0, 0)); paste(lay, th, (tx, ty - 0.03 * self.h + th.height * 0.5))
            m = st.get('mask')
            if st.get('occlude') and m is not None:
                arr = np.asarray(lay).copy(); arr[..., 3] = (arr[..., 3] * (1 - m)).astype(np.uint8); lay = Image.fromarray(arr, 'RGBA')
            top.alpha_composite(lay)

    def _edge_light(self, top, q):
        """玻璃边缘反光：上下沿各一条白蓝亮线，下沿再从窗角向右拖出一条由白到透明的光条（f83-f85）。"""
        S = self.S
        al = Image.new('L', top.size, 0); d = ImageDraw.Draw(al)
        d.line([q[0], q[1]], fill=255, width=max(1, int(3 * S))); d.line([q[3], q[2]], fill=255, width=max(1, int(3 * S)))
        al = al.filter(ImageFilter.GaussianBlur(2 * S))
        st = Image.new('L', top.size, 0); d2 = ImageDraw.Draw(st)
        p0 = max(q[2], q[3], key=lambda p: p[0]); p1 = min(q[2], q[3], key=lambda p: p[0])
        ux, uy = p0[0] - p1[0], p0[1] - p1[1]; n = max(1e-3, math.hypot(ux, uy)); ux, uy = ux / n, uy / n
        if ux < 0.94: ux, uy = 0.94, math.copysign(0.34, uy)                    # 光条大致朝右拖，最多斜 20°
        L = 0.14 * self.w
        for i in range(24):
            u0, u1 = i / 24, (i + 1) / 24
            d2.line([(p0[0] + ux * L * u0, p0[1] + uy * L * u0), (p0[0] + ux * L * u1, p0[1] + uy * L * u1)], fill=int(255 * (1 - u0)), width=max(1, int(4 * S)))
        st = st.filter(ImageFilter.GaussianBlur(6 * S))
        a = np.maximum(np.asarray(al).astype(np.float32) * 1.6, np.asarray(st).astype(np.float32) * 1.8).clip(0, 255).astype(np.uint8)
        glow = Image.new('RGBA', top.size, (225, 238, 255, 0)); glow.putalpha(Image.fromarray(a))
        top.alpha_composite(glow)

    def _spark(self, top, tx, ty):
        """吸入的一瞬：一条竖直细火花线（白芯、外圈橙红光晕，约 6×100px），只亮 1 帧。"""
        S = self.S
        hw, hh = 3 * S, 50 * S
        core = Image.new('L', top.size, 0); ImageDraw.Draw(core).rectangle([tx - hw, ty - hh, tx + hw, ty + hh], fill=255)
        halo = core.filter(ImageFilter.GaussianBlur(8 * S))
        core = core.filter(ImageFilter.GaussianBlur(1.2 * S))
        h_ = np.asarray(halo).astype(np.float32) * 2.2; c_ = np.asarray(core).astype(np.float32)
        a = np.maximum(h_, c_).clip(0, 255)
        w_ = (c_ / 255)[..., None]
        rgb = np.array((255, 120, 60), np.float32) * (1 - w_) + np.array((255, 250, 240), np.float32) * w_
        top.alpha_composite(Image.fromarray(np.dstack([rgb, a]).astype(np.uint8), 'RGBA'))

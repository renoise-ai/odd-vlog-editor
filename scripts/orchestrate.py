"""第 2 步（自动编排版）：先看模板每个镜头位要挂什么包装、包装需要什么，再从素材索引里给每个位挑素材和入点，写 edit_plan.json。

用法：python3 orchestrate.py <工作目录> <模板 id> [--name 署名] [--city 城市] [--card 第一行/第二行/落款] [--caption 一句吐槽]
                            [--lib 素材库目录] [--fine] [--quiet]
  工作目录里没有 footage.json 时，往上一级找（素材库目录），并把 footage.json / footage_notes.json 复制进工作目录（渲染要用）；
  索引统一放在素材库目录的 index/ 里（多个模板的工作目录共用一份）；没有索引时先跑 index_footage.py 建，建不了就退回 plan.py 老派片。
  --fine：emoji-kick 这类 emoji 踢飞开场，再用 openers/wild.py 的 find_kick_window 在入选素材里精跟一次起飞时刻（慢，约 30 秒一条）。

做法（全部代码算，语义只用 footage_notes.json 里的受控字段）：
1 需求表 REQ：每个包装（开场 A、要主体的转场 B、主体特效 C、物体配包装 D、第一批模板的 cue）要什么物体（标签、面积、要不要完整在画内）、
  什么事件（加速 / 急停 / 接触，落在第几秒）、什么状态（静止 / 奔跑），分几档（tiers，档越低效果越打折），满足不了换成哪些同类（alts）。
2 打分：每个（镜头位, 素材, 入点）= 画面分（plan.py 的高分片段）+ 选镜提示和素材语义的匹配 + Σ 包装满足度 × 权重 + 好时刻 − 重复使用；
  入点除了按 1/3 秒网格扫，还从索引里的事件反推（事件时刻 − 包装要求的拍点），让事件正好落在拍点上。
3 分配：开场位先排（开场整体换型要所有硬需求都有素材才算可行），其余按候选最少的位先排；相邻位不用同一段素材、同一段素材的时间不重叠、
  用得越多扣分越多；跳切推近位（zoom）沿用 plan.py 的同素材逐级放大。
4 定包装：选定素材后，每个包装取满足度最高的档或同类替换；都不行就不挂（转场退回 transitions.FALLBACK），理由写进 slot.why 和日志。
输出：计划 template_effects=false，实际要挂的 A/D 写进 tracks、C 写进 slot.effects、换掉的转场写进 transitions、开场写进 hook.type；
计划 orchestra 字段记每个包装的去留。
"""
import argparse, glob, math, os, re, shutil, subprocess, sys
import numpy as np
from common import load_json, save_json, load_template, FPS, song_path
import plan as P
import sharpness

ZOOM_CHAIN = (1.0, 1.3, 1.7)        # 跳切推近链：同一段素材逐级放大
DARK_LUMA, BLACK_LUMA = 50, 30      # 画面亮度中位数（0-255）：低于 50 开始扣分，低于 30 成片里接近黑屏（验收时亮度 22-29 的抛奶盒、抛硬币镜头都被看成黑屏）

HERE = os.path.dirname(os.path.abspath(__file__))

# ======================================================================
# 词表（和各包装代码里实际用的词表一致：decor/*.py、openers/*.py）
# ======================================================================
PEOPLE = ['person', 'face']
ANIMALS = ['cat', 'dog', 'cow', 'sheep', 'horse', 'bird', 'duck', 'deer']
LIVING = PEOPLE + ANIMALS
CUPS = ['cup', 'mug', 'coffee cup', 'glass', 'plastic cup', 'milk tea cup', 'drink cup', 'paper cup', 'can', 'tumbler']   # decor/objects.py CUPS
BOTTLES = ['bottle', 'plastic bottle', 'jar']
OTHERS_D1 = ['ice cream', 'ice cream cone', 'balloon']
VEHICLES = ['car', 'taxi', 'bus', 'tram', 'train', 'truck', 'van', 'cable car']                                     # decor/eyes.py
TREE_TOP = ['tree']
HOUSE = ['house', 'building']
LAMPS = ['wall lamp', 'lamp', 'lantern', 'street lamp', 'pendant light', 'light bulb', 'ceiling light', 'chandelier']   # decor/scene.py
SIGN_COVER = ['traffic sign', 'road sign', 'stop sign', 'street sign']
SIGN_LINES = ['shop sign', 'signboard', 'billboard', 'neon sign', 'traffic light']
PLATES = ['vinyl record', 'record player', 'turntable', 'coaster', 'plate', 'saucer', 'round table', 'tray']
SCREENS = ['phone', 'smartphone', 'cell phone', 'laptop', 'computer monitor', 'television', 'tv screen', 'tv', 'screen']   # openers/autumn.py STANDIN
MIRRORS = ['mirror', 'convex mirror', 'round mirror']
FRAMES = ['window', 'picture frame', 'painting', 'poster']
VESSELS = ['cup', 'glass', 'plastic cup', 'mug', 'bowl', 'basket']
POURERS = ['pitcher', 'jug', 'teapot', 'kettle']
HELD_FLAT = ['leaf', 'card', 'paper', 'ticket', 'postcard', 'book']                                                   # decor/surfaces.py HELD_V
HELD_OTHER = ['phone', 'tumbler', 'cup', 'bowl', 'can', 'bottle', 'box']
PROPS = ['ball', 'balloon', 'bottle', 'can', 'toy', 'plush toy', 'fruit', 'cup', 'mug']                                # openers/wild.py PROPS
ALCOHOL = ['wine bottle', 'beer bottle', 'beer', 'beer can', 'wine glass', 'wine']                                     # decor/scene.py DRINK_VOCAB
SHATTER = ['box', 'balloon', 'poster', 'billboard', 'shop sign', 'neon sign', 'street sign', 'flower', 'plush toy', 'toy', 'statue',
           'clock', 'traffic light', 'umbrella', 'screen', 'cup', 'bottle', 'vase', 'ball']                             # openers/sweet.py
SUBJECT = ['person', 'dog', 'cat', 'cup', 'bottle', 'car', 'bicycle', 'toy']                                            # render.py 转场默认主体
PRODUCT = ['bottle', 'cup', 'mug', 'can', 'phone', 'book', 'toy', 'flower']                                             # openers/fuji.py
POSTER_SUBJ = ['car', 'bus', 'person', 'train', 'tram', 'dog', 'cat']
FG = ['tree trunk', 'pillar', 'pole', 'street lamp', 'person']
GROUND = ['road', 'sidewalk', 'street', 'crosswalk', 'ground', 'floor', 'grass', 'pavement']
MOVERS = ['person', 'dog', 'cat', 'bicycle', 'foot']
# 检测置信度门槛：开放词表检测在远处小物体上误报多（球场上认出「车」「路灯」），小物体/车/牌子要更高
CONF_DEFAULT = 0.25
CONF = dict({k: 0.4 for k in LIVING}, **{k: 0.35 for k in VEHICLES + SIGN_COVER + SIGN_LINES + LAMPS + SCREENS + MIRRORS + PLATES},
            hand=0.3, face=0.3)
CAR_KW = ('车', '的士', '巴士', '公交')
CUP_KW = ('杯', '瓶', '饮', '奶茶', '咖啡', '茶')
# 素材描述里的动物 → 索引标签（索引偶尔把柯基认成牛、猫）
ANIMAL_ZH = (('柯基', 'dog'), ('狗', 'dog'), ('犬', 'dog'), ('猫', 'cat'), ('牛', 'cow'), ('鹿', 'deer'), ('羊', 'sheep'), ('马', 'horse'), ('鸟', 'bird'))
GROUND_WORDS = ('地面', '路面', '斑马线', '草坪', '草地', '球场', '人行道', '石板', '沙滩', '马路', '地上', '碎石', '广场', '步道', '挡墙')

# ======================================================================
# 需求表：包装编号 → 需要什么
#   rel：相对镜头位（0 = 包装开始所在的位，1 = 下一个……）→ dict(hard=是否硬需求, tiers=[档, ...])
#   档：labels 物体标签、area 面积范围（框占 3:4 画面比例）、whole 要完整在画内、frac 这段时间里至少出现的比例、
#       span 要求出现的时间段（'pkg' 包装覆盖的那段 / 'all' 整个镜头位 / 'head' 开头 0.5 秒 / 'tail' 末尾 0.5 秒）、
#       event=dict(kinds, at 秒（相对包装开始）, labels 事件主体)、state=dict(kinds, who)、notes=footage_notes 兜底（标签在 objects 里 / plane 有地面），
#       count 同类物体至少几个、near 要挨着的另一类物体、q 这档的效果折扣、zh 这档的中文说明
#   alts：满足不了时依次换成的同类包装；weight：在打分里的分量
# ======================================================================
def T(zh, labels, q=1.0, **kw): return dict(zh=zh, labels=labels, q=q, **kw)


KICK_AT = 14 / FPS                 # openers/wild.py KICK_K：A6 原片起飞拍点在第 1 镜第 14 帧
HIT_STILL = dict(kinds=['still'])

REQ = {
    # ---------- A 开场 ----------
    'A3': dict(zh='贴纸字标题', weight=1.0, alts=[], rel={
        0: dict(hard=False, tiers=[T('有树干/柱子/人当前景夹字', FG, 1.0, frac=0.3, notes='foreground'), T('画面稳、天空干净', [], 0.6, calm=True)])}),
    'A4': dict(zh='毛笔歌词落地', weight=0.5, alts=[], rel={0: dict(hard=False, tiers=[T('画面稳', [], 1.0, calm=True)])}),
    'A5': dict(zh='橘子砸中主体', weight=3.0, alts=['A6', 'A3'], rel={
        0: dict(hard=False, tiers=[T('俯拍地面有人/动物走过', MOVERS, 1.0, frac=0.3, notes='plane', text_has=('俯拍',)),
                                   T('地面上有人/动物走过', MOVERS, 0.85, frac=0.3, notes='plane'), T('有地面', GROUND, 0.7, notes='plane')]),
        1: dict(hard=True, tiers=[T('动物静止不动（被砸前）', ANIMALS, 1.0, area=(0.02, 0.7), frac=0.7, state=dict(kinds=['still'], who=ANIMALS)),
                                  T('动物在画面里', ANIMALS, 0.8, area=(0.02, 0.7), frac=0.7),
                                  T('人静止不动', ['person'], 0.7, area=(0.03, 0.7), frac=0.7, state=dict(kinds=['still'], who=['person'])),
                                  T('人在画面里', ['person'], 0.55, area=(0.04, 0.7), frac=0.7)])}),
    'A6': dict(zh='emoji 踢飞', weight=3.0, alts=['A5', 'A3'], rel={
        0: dict(hard=True, tiers=[   # 起飞动机三档：小物体突然加速 > 小物体和人/动物分开 > 小物体完整在画面里（emoji 按拍点自己飞）
            T('小物体在拍点突然加速（被踢/被扔/被撞）', PROPS, 1.0, area=(0.0015, 0.1), whole=True, frac=0.6, span='pre',
              event=dict(kinds=['accelerate', 'hit'], at=KICK_AT, labels=PROPS)),
            T('小物体在拍点和人/动物分开', PROPS, 0.8, area=(0.0015, 0.1), whole=True, frac=0.6, span='pre',
              event=dict(kinds=['contact', 'exit', 'stop'], at=KICK_AT, labels=PROPS)),
            T('小物体完整在画面里（没有起飞动作）', PROPS, 0.45, area=(0.0015, 0.1), whole=True, frac=0.7, span='pre')]),
        1: dict(hard=False, tiers=[T('有路牌/招牌可以撞', SIGN_COVER + SIGN_LINES + ['poster'], 1.0, area=(0.003, 0.4), frac=0.5)]),
        2: dict(hard=False, tiers=[T('有手/人/杯子当前景', ['hand', 'person', 'cup', 'bottle'], 1.0, frac=0.4)])}),
    'A7': dict(zh='手机通知炸场', weight=0.5, alts=[], rel={0: dict(hard=False, tiers=[T('有人', ['person'], 1.0, frac=0.5)])}),
    'A8': dict(zh='3D 微信卡', weight=1.0, alts=[], rel={
        0: dict(hard=False, tiers=[T('有手机/杯子/手', ['phone', 'screen', 'cup', 'mug', 'hand'], 1.0, frac=0.4)])}),
    'A8b': dict(zh='产品飞入悬浮', weight=2.0, alts=[], rel={
        0: dict(hard=True, tiers=[T('有完整的产品（杯/瓶/罐/手机/书/玩偶/花）', PRODUCT, 1.0, area=(0.01, 0.45), whole=True, frac=0.6)]),
        1: dict(hard=False, tiers=[T('下一镜有车/人/动物主体', POSTER_SUBJ, 1.0, area=(0.02, 0.8), frac=0.5)])}),
    'A9': dict(zh='歌曲海报', weight=2.0, alts=[], rel={
        0: dict(hard=True, tiers=[T('有车', VEHICLES, 1.0, area=(0.02, 0.8), frac=0.6), T('有人/动物', ['person', 'dog', 'cat'], 0.8, area=(0.03, 0.8), frac=0.6)])}),
    'A10': dict(zh='复古窗口', weight=1.0, alts=[], rel={
        1: dict(hard=False, tiers=[T('下一镜有主体', ['person', 'cup', 'bottle', 'toy', 'dog', 'cat', 'car', 'flower'], 1.0, area=(0.02, 0.8), frac=0.5)])}),
    'A11': dict(zh='正在播放小组件', weight=1.0, alts=[], rel={
        0: dict(hard=False, tiers=[T('有手/人', ['hand', 'person'], 1.0, frac=0.4)]),
        1: dict(hard=False, tiers=[T('手里有叶子/花/杯/手机/书', ['leaf', 'flower', 'cup', 'bottle', 'phone', 'book', 'hand'], 1.0, frac=0.4)])}),
    # ---------- C 主体特效 ----------
    'C1': dict(zh='受击红闪', weight=1.5, alts=['C2'], rel={0: dict(hard=True, tiers=[
        T('人/动物在这一刻急停或被碰到', LIVING, 1.0, area=(0.02, 0.8), frac=0.6, event=dict(kinds=['hit', 'stop', 'contact'], at=0.0, labels=LIVING)),
        T('有人/动物', LIVING, 0.7, area=(0.02, 0.8), frac=0.6)])}),
    'C2': dict(zh='主体闪白', weight=1.0, alts=[], rel={0: dict(hard=True, tiers=[T('有清楚的主体', SUBJECT, 1.0, area=(0.02, 0.8), frac=0.6)])}),
    'C3': dict(zh='全息分身', weight=1.5, alts=['C5', 'C2'], rel={0: dict(hard=True, tiers=[T('有人', ['person'], 1.0, area=(0.03, 0.8), frac=0.7)])}),
    'C5': dict(zh='克隆拖尾', weight=1.5, alts=['C3', 'C2'], rel={0: dict(hard=True, tiers=[
        T('主体在跑/走', SUBJECT, 1.0, area=(0.02, 0.8), frac=0.6, state=dict(kinds=['run', 'walk', 'play'], who=SUBJECT)),
        T('有主体', SUBJECT, 0.6, area=(0.02, 0.8), frac=0.6)])}),
    'C6': dict(zh='碎裂掉落', weight=1.5, alts=['C2'], rel={0: dict(hard=True, tiers=[T('有可碎的物体', SHATTER, 1.0, area=(0.01, 0.6), frac=0.6)])}),
    'C8': dict(zh='镜内滚转', weight=0.3, alts=[], rel={0: dict(hard=False, tiers=[T('画面稳', [], 1.0, calm=True)])}),
    # ---------- D 物体配包装 ----------
    'D1': dict(zh='杯瓶拟人', weight=2.0, alts=['D9', 'D11', 'D10'], rel={0: dict(hard=True, tiers=[
        T('两个杯子并排', CUPS + BOTTLES, 1.0, area=(0.006, 0.4), frac=0.5, count=2, when='两杯', kw=CUP_KW),
        T('杯子/瓶子完整在画面里', CUPS + BOTTLES + OTHERS_D1, 1.0, area=(0.006, 0.45), whole=True, frac=0.5, kw=CUP_KW),
        T('杯子/瓶子（部分出画）', CUPS + BOTTLES + OTHERS_D1, 0.7, area=(0.006, 0.6), frac=0.5, kw=CUP_KW)])}),
    'D2': dict(zh='车头卡通眼', weight=2.0, alts=['D3', 'D1'], rel={0: dict(hard=True, tiers=[
        T('有车（挡风玻璃够大）', VEHICLES, 1.0, area=(0.03, 0.8), frac=0.6, kw=CAR_KW),
        T('有远处的车', VEHICLES, 0.6, area=(0.008, 0.8), frac=0.5, kw=CAR_KW)])}),
    'D3': dict(zh='树冠大眼睛', weight=2.0, alts=['D2', 'D5', 'D4'], rel={0: dict(hard=True, tiers=[
        T('有树冠', TREE_TOP, 1.0, area=(0.03, 0.9), frac=0.6, notes='objects'),
        T('有房子墙面', HOUSE, 0.75, area=(0.04, 0.95), frac=0.6, notes='objects'),
        T('有路灯头', ['street lamp'], 0.6, area=(0.003, 0.5), frac=0.6, notes='objects')])}),
    'D4': dict(zh='灯亮藤蔓开花', weight=2.0, alts=['D5', 'D3'], rel={0: dict(hard=True, tiers=[
        T('有灯', LAMPS, 1.0, area=(0.002, 0.4), frac=0.6, notes='objects', kw=('灯',))])}),
    'D5': dict(zh='emoji 盖路牌', weight=2.0, alts=['D4', 'D3'], rel={0: dict(hard=True, tiers=[
        T('有路牌（盖 emoji）', SIGN_COVER, 1.0, area=(0.002, 0.3), frac=0.6, notes='objects'),
        T('有招牌/红绿灯（三根强调线）', SIGN_LINES, 0.85, area=(0.003, 0.5), frac=0.6, notes='objects')])}),
    'D6': dict(zh='圆盘换图', weight=2.0, alts=['D1', 'D7'], rel={0: dict(hard=True, tiers=[
        T('有唱片/盘子/杯垫这类圆形平面', PLATES, 1.0, area=(0.01, 0.7), frac=0.6)])}),
    'D7': dict(zh='屏幕橘子雨', weight=2.5, alts=[], rel={0: dict(hard=True, tiers=[   # openers/autumn.py STANDIN 替身顺序
        T('有手机/电脑/电视屏幕', SCREENS, 1.0, area=(0.01, 0.45), frac=0.6, kw=('手机', '屏幕', '电脑', '电视')),
        T('有镜子当屏幕', MIRRORS, 0.85, area=(0.01, 0.45), frac=0.6, kw=('镜子', '凸面镜', '反光镜')),
        T('有窗框/画框/海报当屏幕', FRAMES, 0.7, area=(0.02, 0.45), frac=0.6, kw=('画框', '壁画', '窗', '海报', '相框', '名画')),
        T('有杯子/碗当容器', VESSELS, 0.6, area=(0.01, 0.45), frac=0.6, kw=('杯', '碗', '篮')),
        T('替身占画面 45% 以上（只能从底边堆）', SCREENS + MIRRORS + FRAMES, 0.25, area=(0.45, 1.0), frac=0.6),
        T('都没有：整个画面当屏幕', [], 0.15)])}),
    'D8': dict(zh='地面', weight=2.0, alts=[], rel={0: dict(hard=True, tiers=[
        T('俯拍地面有人/动物走过', MOVERS, 1.0, frac=0.4, notes='plane', need_plane=True, text_has=('俯拍',)),
        T('地面上有人/动物走过', MOVERS, 0.85, frac=0.4, notes='plane', need_plane=True),
        T('有平整地面', GROUND, 0.7, notes='plane', need_plane=True)])}),
    'D9': dict(zh='手持叶子、卡片', weight=2.0, alts=['D1', 'D10'], rel={0: dict(hard=True, tiers=[
        T('手里拿着叶子/卡片/书', HELD_FLAT, 1.0, area=(0.005, 0.5), frac=0.5, near='hand'),
        T('手里拿着手机/杯子/瓶子', HELD_OTHER, 0.8, area=(0.005, 0.5), frac=0.5, near='hand')])}),
    'D10': dict(zh='人物情绪符号', weight=1.5, alts=['D11'], rel={0: dict(hard=True, tiers=[
        T('人脸清楚', ['face'], 1.0, area=(0.004, 0.5), frac=0.5),
        T('有人（头在画里）', ['person'], 0.8, area=(0.02, 0.9), frac=0.6)])}),
    'D11': dict(zh='动物情绪符号', weight=1.5, alts=['D10'], rel={0: dict(hard=True, tiers=[
        T('动物在做模板要的动作', ANIMALS, 1.0, area=(0.015, 0.9), frac=0.6, state=dict(kinds=None, who=ANIMALS)),
        T('有动物', ANIMALS, 0.85, area=(0.015, 0.9), frac=0.6)])}),
    'D12': dict(zh='未成年人禁止饮酒', weight=1.5, alts=['D1'], rel={0: dict(hard=True, tiers=[
        T('有酒瓶/酒杯', ALCOHOL, 1.0, area=(0.004, 0.6), frac=0.5, kw=('酒',))])}),
    'D13': dict(zh='手边粉笔星', weight=2.0, alts=[], rel={0: dict(hard=True, tiers=[
        T('手入镜', ['hand'], 1.0, area=(0.01, 0.6), frac=0.5),
        T('手里拿着小东西', ['hand', 'cup', 'mug', 'bottle', 'phone', 'toy'], 0.8, frac=0.4, near='hand')])}),
    # 渲染器自己画的开场（title_3d 等）：模板要求立在主体上时，第一镜要挑得到那个主体
    'A13': dict(zh='拼贴海报开场', weight=2.5, alts=[], rel={0: dict(hard=False, tiers=[
        T('上半部大片蓝天', [], 1.0, text_has=('纯蓝天', '大片纯蓝天', '只剩纯蓝天', '蓝天')),
        T('有天空', [], 0.6, text_has=('天空', '晚霞', '白云'))])}),
    'title_3d': dict(zh='片名立在车顶', weight=2.5, alts=[], rel={0: dict(hard=False, tiers=[
        T('列车/电车迎面开来', ['train', 'tram', 'bus'], 1.0, area=(0.04, 0.85), frac=0.5),
        T('汽车迎面开来', ['car', 'truck', 'van'], 0.8, area=(0.04, 0.85), frac=0.5)])}),
    'D14': dict(zh='抠图手剪贴纸', weight=1.5, alts=[], rel={0: dict(hard=True, tiers=[
        T('有清楚的物件/动物', ['cup', 'mug', 'bottle', 'toy', 'statue', 'cat', 'dog'], 1.0, area=(0.03, 0.6), frac=0.6),
        T('有清楚的主体', SUBJECT, 0.8, area=(0.03, 0.6), frac=0.6)])}),
    # ---------- 第一批模板的 cue（贴纸/涂鸦由 decorate.py 按主体画，这里只让镜头位挑到对的主体） ----------
    'cue:scribble': dict(zh='涂鸦（人）', weight=0.8, alts=[], rel={0: dict(hard=False, tiers=[T('有人', ['person'], 1.0, area=(0.03, 0.9), frac=0.6)])}),
    'cue:anger': dict(zh='生气符号（人）', weight=0.8, alts=[], rel={0: dict(hard=False, tiers=[T('人脸清楚', ['face'], 1.0, frac=0.5), T('有人', ['person'], 0.7, area=(0.03, 0.9), frac=0.6)])}),
    'cue:sweat': dict(zh='汗滴（人）', weight=0.8, alts=[], rel={0: dict(hard=False, tiers=[T('人脸清楚', ['face'], 1.0, frac=0.5), T('有人', ['person'], 0.7, area=(0.03, 0.9), frac=0.6)])}),
    'cue:question': dict(zh='问号（人/宠物）', weight=0.8, alts=[], rel={0: dict(hard=False, tiers=[T('有人/宠物', LIVING, 1.0, area=(0.03, 0.9), frac=0.6)])}),
    'cue:surprise_lines': dict(zh='惊讶线（人）', weight=0.8, alts=[], rel={0: dict(hard=False, tiers=[T('有人', ['person'], 1.0, area=(0.03, 0.9), frac=0.6)])}),
    'cue:halo_stars': dict(zh='光环星星（宠物/人）', weight=0.8, alts=[], rel={0: dict(hard=False, tiers=[T('有宠物', ANIMALS, 1.0, area=(0.03, 0.9), frac=0.6), T('有人', ['person'], 0.7, area=(0.03, 0.9), frac=0.6)])}),
    'cue:sparkle_stars': dict(zh='闪光星星（手里小物）', weight=0.8, alts=[], rel={0: dict(hard=False, tiers=[T('手里拿着小物件', ['hand'] + PROPS + HELD_FLAT, 1.0, frac=0.5)])}),
    'cue:burst_lines': dict(zh='放射线（物体/宠物）', weight=0.8, alts=[], rel={0: dict(hard=False, tiers=[T('有清楚的物体或宠物', CUPS + BOTTLES + PROPS + ANIMALS, 1.0, area=(0.01, 0.7), frac=0.6)])}),
    'cue:heart_burst': dict(zh='爱心（地上小物）', weight=0.8, alts=[], rel={0: dict(hard=False, tiers=[T('地上有小物件/标志', PROPS + SIGN_COVER, 1.0, area=(0.002, 0.2), frac=0.5)])}),
    'cue:title_big': dict(zh='大标题（有人走过）', weight=0.8, alts=[], rel={0: dict(hard=False, tiers=[T('有人走过', ['person'], 1.0, frac=0.4, state=dict(kinds=['walk', 'run'], who=['person']))])}),
    'cue:sticker_pop': dict(zh='抠图贴纸弹出', weight=0.8, alts=[], rel={0: dict(hard=False, tiers=[T('有清楚的主体', SUBJECT, 1.0, area=(0.03, 0.7), frac=0.6)])}),
    'cue:pip_preview': dict(zh='下一镜预告', weight=0.8, alts=[], rel={1: dict(hard=False, tiers=[T('下一镜有清楚的主体', SUBJECT, 1.0, area=(0.03, 0.7), frac=0.6)])}),
    'cue:handwrite_word': dict(zh='手写字', weight=0.3, alts=[], rel={0: dict(hard=False, tiers=[T('画面稳', [], 1.0, calm=True)])}),
}
# 第一批模板的 cue 直接挂成 D 类轨道：(包装, 轨道参数) 按顺序试，前面的素材满足不了就用后面的（人 → D10、动物 → D11，kind 是 creatures.py 的符号）
CUE_D = {
    'cartoon_eyes': [('D2', dict(style='round_brow')), ('D3', {}), ('D1', {})],      # 第一批（便签快闪 07）是扁平圆眼加眉，不是富士山下的写实挡风玻璃眼
    'anger': [('D10', dict(kind='ov_anger')), ('D11', dict(kind='ov_anger'))],
    'sweat': [('D10', dict(kind='ov_sweat')), ('D11', dict(kind='ov_sweat'))],
    'question': [('D10', dict(kind='ov_question')), ('D11', dict(kind='ov_question'))],
    'scribble': [('D10', dict(kind='ov_scribble')), ('D11', dict(kind='ov_scribble'))],
    'surprise_lines': [('D10', dict(kind='ov_surprise_lines')), ('D11', dict(kind='ov_surprise_lines'))],
    'burst_lines': [('D10', dict(kind='ov_burst_lines')), ('D11', dict(kind='ov_burst_lines')), ('D5', dict(mode='lines'))],
    'halo_stars': [('D10', dict(kind='ov_halo_stars')), ('D11', dict(kind='ov_halo_stars'))],
    'qqq': [('D10', dict(kind='ov_qqq')), ('D11', dict(kind='ov_qqq'))],
    'sparkle_stars': [('D13', {})],
    'heart_burst': [('D8', dict(mode='chalk_heart'))],
    'sticker_pop': [('D14', {})],
    'white_ticks': [('D11', dict(kind='ov_white_ticks')), ('D10', dict(kind='ov_white_ticks'))],
    'handwrite_word': [('D11', dict(kind='ov_handwrite_word')), ('D10', dict(kind='ov_handwrite_word'))],
}
# 没有对应 D 轨道的 cue：title_big / pip_preview 渲染器自己画（只挑主体）
CUE_NO_D = {}



def note_kind(spec):
    """模板 note 里写明的情绪符号种类（decor/creatures 的关键词表）。先加载 openers：decor 和 openers 互相引用，
    decor 先于 openers 加载时 openers 会拿到一张没填完的 D 类登记表，编排出来的 D 类包装就全丢了。"""
    import openers  # noqa: F401
    from decor.creatures import _note_kind
    return _note_kind(spec)


def note_variant(pid, spec):
    """模板 note 里写明的符号 / 杯瓶拟人变体：D10、D11 查 creatures 的关键词表，D1 查 objects 的关键词表。"""
    if pid in ('D10', 'D11'): return note_kind(spec)
    if pid == 'D1':
        import openers  # noqa: F401
        from decor.objects import NOTE_WORDS
        txt = (spec.get('note') or '') + (spec.get('target') or '')
        return next((v for k, v in NOTE_WORDS if k in txt), None)
    return None


# 地面印歌词：渲染要找刷漆标线（斑马线、车道线）才印得上，草地、石板不行
STRIPE_WORDS = ('斑马线', '标线', '车道线', '人行横道')
D8_LYRIC = dict(zh='地面印歌词', weight=2.0, alts=[], rel={0: dict(hard=True, tiers=[
    T('俯拍斑马线/标线，有人走过', MOVERS, 1.0, frac=0.4, notes='plane', need_plane=True, text_has=STRIPE_WORDS),
    T('有斑马线/标线', GROUND + MOVERS, 0.85, notes='plane', need_plane=True, text_has=STRIPE_WORDS)])})

PID_OF = {id(v): k for k, v in REQ.items()}
PID_OF[id(D8_LYRIC)] = 'D8'

# ======================================================================
# 素材档案（profile_footage.py，看帧的 Agent 一次判成的受控字段）和歌词意境（lyric_tags.json）
# ======================================================================
def prof_key(pid, rel):
    """包装在相对镜头位 rel 上 → 素材档案里的包装编号（A5、A6 的第二镜单独判）。"""
    if pid in ('A5', 'A6'): return {0: pid, 1: pid + ('hit' if pid == 'A5' else 'sign')}.get(rel)
    if pid.startswith('cue:'): return None
    if pid.startswith('B'): return pid                  # 转场：上一镜尾 / 下一镜头都按这个转场编号判
    return pid if rel == 0 else None


# 要贴在具体东西上、或要素材里有动机的包装：只挂在档案判了 ≥ 2 分的素材上（硬门槛）；其余包装档案分只当加分
GATED = {'A5hit', 'A6', 'A6sign', 'A8b', 'A9', 'C1', 'C3', 'C5', 'C6', 'C7'} | {f'D{i}' for i in range(1, 13)}
EVENT_GATED = {'A6', 'C1'}                                                             # 素材索引的打击事件也算动机
CLOSING = {'日落', '夕阳', '背影', '远方', '告别', '夜景', '月亮', '烟花', '独处', '思念'}     # 适合放片尾的意象
OPENING_SHOT = {'远景', '航拍', '俯拍'}                                                     # 适合开头交代地点的景别
VARIANT_KEY = {'D10': 'kind', 'D11': 'kind', 'D1': 'variant', 'D5': 'mode'}                # 档案的 variant 写进轨道的哪个参数


# ---------- 入选复核用的判断（词表、置信度、面积取自各轨道代码：decor/*.py、openers/*.py） ----------
def _hits(det, labels, cmin, amin=0.0, amax=1.0, inside=False):
    out = []
    for objs in det or []:
        out.append([o for o in objs if o['label'] in labels and o['conf'] >= cmin and amin <= (o['box'][2] - o['box'][0]) * (o['box'][3] - o['box'][1]) <= amax
                    and (not inside or (o['box'][0] > 0.02 and o['box'][1] > 0.02 and o['box'][2] < 0.98 and o['box'][3] < 0.98))])
    return out


def _nframes(fr, L, vocab, labels, conf, cmin, amin=0.0, amax=1.0, inside=False):
    det = L.detect_frames(fr, vocab, conf=conf)
    if det is None: return len(fr)
    return sum(1 for h in _hits(det, labels, cmin, amin, amax, inside) if h)


def _v_d3(fr, L):
    from decor.eyes import TreeEyes
    return TreeEyes._place(None, fr[len(fr) // 2]) is not None


def _v_d7(fr, L):
    from openers.autumn import STANDIN, POURERS
    voc = [l for _, ls, _ in STANDIN for l in ls] + POURERS + ['person', 'hand']
    det = L.detect_frames(fr[:1], voc, conf=0.12)
    if det is None: return True
    for _, ls, _ in STANDIN:
        if _hits(det, ls, 0.2, 0.005, 0.45)[0]: return True       # 替身占画面 45% 以上只能从底边堆，算复核不过
    return False


def _v_d8(fr, L):
    """decor/surfaces.py GroundDecor._ground_box 的同款判断：画面底部 15% 中位色当种子、连着底边的同色大块占画面 12% 以上。"""
    import cv2
    sm = cv2.medianBlur(cv2.resize(fr[0], (270, 360), interpolation=cv2.INTER_AREA), 7)
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB).astype(np.float32)
    d = np.linalg.norm(lab - np.median(lab[306:].reshape(-1, 3), axis=0), axis=2)
    m = cv2.morphologyEx((d < 16).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m, 4)
    ids = [i for i in range(1, n) if st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT] >= 355]
    return bool(ids) and (lab_ == max(ids, key=lambda i: st[i, cv2.CC_STAT_AREA])).mean() >= 0.15


def _v_d9(fr, L):
    from decor.surfaces import HELD_V
    det = L.detect_frames(fr, HELD_V, conf=0.1)
    if det is None: return True
    for objs in det:
        hands = [o['box'] for o in objs if o['label'] == 'hand' and o['conf'] >= 0.15]
        for o in objs:
            if o['label'] == 'hand' or o['conf'] < 0.15: continue
            b = o['box']
            if any(not (b[2] < h[0] - 0.03 or h[2] < b[0] - 0.03 or b[3] < h[1] - 0.03 or h[3] < b[1] - 0.03) for h in hands): return True
    return False


def _v_a13(fr, L):
    from openers.collage import _sky_mask
    return float(_sky_mask(fr[0]).mean()) >= 0.15


def _feasible(mod):
    def f(frames, spec, tpl):
        import openers  # noqa: F401  decor 和 openers 互相引用，先加载 openers
        import importlib
        return importlib.import_module(mod).feasible(frames, spec, tpl)
    return f


# 和渲染走同一套判断代码的包装（decor 模块里的 feasible）：编排挑中的，渲染一定画得出来
FEASIBLE = {'D2': _feasible('decor.eyes'), 'D3': _feasible('decor.eyes'), 'D8': _feasible('decor.surfaces'), 'D9': _feasible('decor.surfaces')}

VERIFY = {
    'A13': _v_a13,
    'D1': lambda fr, L: _nframes(fr, L, CUPS + BOTTLES + OTHERS_D1 + POURERS + ['hand', 'person'], CUPS + BOTTLES + OTHERS_D1, 0.1, 0.2, 0.004) >= 2,
    'D2': lambda fr, L: _nframes(fr, L, VEHICLES, VEHICLES, 0.12, 0.25, 0.02) >= 2,
    'D3': _v_d3,
    'D4': lambda fr, L: _nframes(fr[:1], L, LAMPS + ['person', 'tree', 'building', 'window', 'sign'], LAMPS, 0.12, 0.2) >= 1,
    'D5': lambda fr, L: _nframes(fr[:1], L, SIGN_COVER + SIGN_LINES + ['person', 'car', 'tree', 'building', 'window'], SIGN_COVER + SIGN_LINES, 0.12, 0.2) >= 1,
    'D6': lambda fr, L: _nframes(fr, L, PLATES + ['cup', 'mug', 'glass', 'bottle', 'hand', 'person', 'phone', 'book'], PLATES, 0.1, 0.2) >= 1,
    'D7': _v_d7,
    'D8': _v_d8,
    'D9': _v_d9,
    'D10': lambda fr, L: _nframes(fr, L, ['person', 'face'], ['person'], 0.3, 0.4, 0.02) >= 2,
    'D11': lambda fr, L: _nframes(fr, L, ANIMALS + ['person'], ANIMALS, 0.3, 0.4, 0.015) >= 2,
    'D12': lambda fr, L: _nframes(fr, L, ALCOHOL + ['bottle', 'cup', 'glass', 'mug', 'can', 'person', 'hand'], ALCOHOL + ['bottle', 'glass'], 0.12, 0.2, 0.003) >= 1,
    'A5': lambda fr, L: _nframes(fr, L, ['cat', 'dog', 'person', 'cow', 'bird'], ['cat', 'dog', 'person', 'cow', 'bird'], 0.3, 0.4, 0.02) >= 2,
    'A6': lambda fr, L: _nframes(fr, L, PROPS + LIVING, PROPS, 0.15, 0.15, 0.0015, 0.1, inside=True) >= 2,
    'A8b': lambda fr, L: _nframes(fr, L, PRODUCT, PRODUCT, 0.15, 0.2, 0.01, 0.45) >= 2,
    'A9': lambda fr, L: _nframes(fr, L, POSTER_SUBJ, POSTER_SUBJ, 0.2, 0.3, 0.02) >= 2,
}


# ---------- 包装播完需要的最短时长（秒）：取模板原片里这个包装从出现到动作结束的实测时长（各模板 effects 的 t1 − t0 最短的一次），
#            再按类型给下限（D 类 0.5 秒：符号弹出 + 停留；开场 A 类 0.8 秒）。没在原片出现过的用同类默认值。
def _measured():
    import glob, json
    from common import TEMPLATES
    d = {}
    for p in glob.glob(os.path.join(TEMPLATES, '*', 'template.json')):
        for s in json.load(open(p, encoding='utf-8'))['slots']:
            for e in s.get('effects') or []:
                if 't0' in e and 't1' in e: d.setdefault(e['id'], []).append(e['t1'] - e['t0'])
    return d


_M = _measured()
MIN_DUR = {pid: round(max(min(_M.get(pid, [{'A': 0.8, 'C': 0.3, 'D': 0.6}[pid[0]]])), {'A': 0.8, 'C': 0.1, 'D': 0.5}[pid[0]]), 3)
           for pid in REQ if pid[0] in 'ACD'}
# 转场在切点前（上一镜尾）/ 切点后（下一镜头）各占几帧：先看 transitions.handles，没有余量帧的按转场函数的 frames 参数和原片切点位置分
TR_BEFORE = {'B12', 'B19', 'B19g', 'B20', 'B9', 'B16', 'C7', 'B18', 'B17'}      # 动画主要在切点前（上一镜尾巴）
TR_AFTER = {'B13', 'B14', 'B15', 'B21', 'C4', 'B4', 'B7', 'B8'}                 # 动画主要在切点后（下一镜开头）


def trans_span(spec):
    """(占上一镜尾巴的秒数, 占这一镜开头的秒数)。"""
    if not spec or spec.get('id', 'hard') == 'hard': return 0.0, 0.0
    n = int(spec.get('frames', 8)) + int(spec.get('hold', 0))
    tid = spec['id']
    if tid in TR_BEFORE: return n / FPS, 0.0
    if tid in TR_AFTER: return 0.0, n / FPS
    return n / 2 / FPS, n / 2 / FPS


def same_source(foot, clips):
    """同源素材算同一段：AI 生成的镜头（generated: true）和它的来源素材。来源取 footage.json 的 source 字段；
    没有时按索引里检测到的物体分布找最像的一段（余弦相似 ≥ 0.85 才认）。返回 {素材id: 组id}。"""
    g = {c['id']: c['id'] for c in foot['clips']}
    def hist(cl):
        h = {}
        for f in cl.dets:
            for o in f:
                if o.get('conf', 0) >= 0.25: h[o['label']] = h.get(o['label'], 0) + 1
        return h
    for c in foot['clips']:
        if not c.get('generated'): continue
        src = c.get('source')
        if not src:
            h0 = hist(clips[c['id']]); best = (0.0, None)
            for cid, cl in clips.items():
                if cid == c['id'] or cl.c.get('generated'): continue
                h1 = hist(cl); ks = set(h0) | set(h1)
                num = sum(h0.get(k, 0) * h1.get(k, 0) for k in ks)
                den = math.sqrt(sum(v * v for v in h0.values()) * sum(v * v for v in h1.values())) or 1
                if num / den > best[0]: best = (num / den, cid)
            if best[0] >= 0.85: src = best[1]
        if src in g:
            g[c['id']] = g[src]
            print(f'同源素材：{c["id"]} 是从 {src} 生成的，同一条片子里只用其一', flush=True)
    return g

def _trans_req(tid):
    """转场的需求：transitions.NEEDS 里上一镜/下一镜要主体的，分别要求上一镜末尾 / 下一镜开头 0.5 秒有清楚的主体。"""
    import transitions as tr
    pn, nn = tr.NEEDS.get(tid, ((), ()))
    rel = {}
    if pn: rel[-1] = dict(hard=True, tiers=[T('上一镜末尾有清楚的主体', SUBJECT, 1.0, area=(0.02, 0.85), frac=0.7, span='tail')])
    if nn: rel[0] = dict(hard=True, tiers=[T('这一镜开头有清楚的主体', SUBJECT, 1.0, area=(0.02, 0.85), frac=0.7, span='head')])
    if not rel: return None
    fb = tr.FALLBACK.get(tid)
    return dict(zh=tr.NAMES.get(tid, tid), weight=2.0, alts=[], rel=rel, fallback=fb)      # 原片转场和包装同等重要：优先挑做得出原片转场的素材


def pkg_name(pid):
    if pid in REQ: return REQ[pid]['zh']
    try:
        import transitions as tr
        return tr.NAMES.get(pid, pid)
    except Exception: return pid


# ======================================================================
# 素材索引的查询（index_footage.py 的格式，见 step5 接口约定）
# ======================================================================
class Clip:
    def __init__(self, c, idx, note, prof=None):
        self.c, self.id, self.dur = c, c['id'], float(c['duration'])
        self.note = note or {}
        self.prof = prof
        sp = {lab for zh, lab in ANIMAL_ZH if zh in str(self.note.get('subject', ''))} | (set(self.note.get('objects') or []) & set(ANIMALS))
        if len(sp) == 1 and idx:                     # 素材描述里只有一种动物：其他动物标签改成它（以人工语义为准）
            a0 = next(iter(sp))
            fix = lambda o: dict(o, label=a0) if o.get('label') in ANIMALS and o.get('label') != a0 else o
            idx = dict(idx, dets=[[fix(o) for o in f] for f in idx.get('dets') or []], tracks=[fix(t) for t in idx.get('tracks') or []],
                       state=[dict(x, who=a0) if x.get('who') in ANIMALS else x for x in idx.get('state') or []])
            for t_ in idx['tracks']:
                t_['events'] = [dict(e, **({'with': a0} if e.get('with') in ANIMALS else {})) for e in t_.get('events') or []]
        self.idx = idx
        self.t = np.asarray(idx.get('t') or [], float) if idx else np.zeros(0)
        self.dets = (idx.get('dets') or []) if idx else []
        n = len(self.t)
        self.cam = np.asarray((idx.get('cam') or [0] * n)[:n], float) if idx else np.zeros(0)
        self.act = np.asarray((idx.get('act') or [0] * n)[:n], float) if idx else np.zeros(0)
        self.labels = {o['label'] for f in self.dets for o in f}
        self.events = []
        for tr in (idx.get('tracks') or []) if idx else []:
            for e in tr.get('events') or []:
                self.events.append(dict(e, label=tr.get('label')))
        self.states = (idx.get('state') or []) if idx else []
        self.wins = c.get('windows') or []
        self._cache = {}
        txt = ' '.join(str(self.note.get(k) or '') for k in ('subject', 'plane', 'note'))
        self.has_plane = bool(self.note.get('plane')) and any(w in str(self.note.get('plane')) for w in GROUND_WORDS) \
            or any(w in str(self.note.get('subject', '')) for w in ('俯拍', '斑马线', '地面'))
        self.text = txt
        self.objects = set(self.note.get('objects') or [])

    def rng(self, a, b):
        """采样时刻落在 [a, b] 里的下标范围。"""
        return int(np.searchsorted(self.t, a - 1e-6)), int(np.searchsorted(self.t, b + 1e-6))

    def ok_arr(self, labels, area, whole, count):
        """每个采样时刻：有没有满足条件的物体、最大面积、框。按条件缓存。"""
        key = (tuple(labels), area, whole, count)
        if key in self._cache: return self._cache[key]
        lab = set(labels); lo, hi = area or (0.0, 1.0)
        ok = np.zeros(len(self.t), bool); ar = np.zeros(len(self.t)); boxes = [None] * len(self.t)
        for j, objs in enumerate(self.dets[:len(self.t)]):
            hit = []
            for o in objs:
                if o['label'] not in lab or o.get('conf', 1.0) < CONF.get(o['label'], CONF_DEFAULT): continue
                b = o['box']; a_ = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
                if not (lo <= a_ <= hi): continue
                if whole and not (b[0] > 0.02 and b[1] > 0.02 and b[2] < 0.98 and b[3] < 0.98): continue
                hit.append((a_, b, o))
            if len(hit) >= (count or 1):
                ok[j] = True; best = max(hit, key=lambda x: x[0]); ar[j] = best[0]; boxes[j] = (best[1], best[2]['label'])
        self._cache[key] = (ok, ar, boxes)
        return self._cache[key]

    def near_frac(self, labels, other, a, b):
        """[a, b] 里 labels 的框和 other 的框挨着的采样比例（手里拿着东西）。"""
        i0, i1 = self.rng(a, b)
        if i1 <= i0: return 0.0
        n = 0
        for objs in self.dets[i0:i1]:
            A = [o['box'] for o in objs if o['label'] in labels]; B = [o['box'] for o in objs if o['label'] == other]
            if any(not (x[2] < y[0] - 0.03 or y[2] < x[0] - 0.03 or x[3] < y[1] - 0.03 or y[3] < x[1] - 0.03) for x in A for y in B): n += 1
        return n / (i1 - i0)

    def mean(self, arr, a, b, default=0.0):
        i0, i1 = self.rng(a, b)
        return float(arr[i0:i1].mean()) if i1 > i0 and len(arr) else default

    def state_frac(self, kinds, who, a, b):
        tot = 0.0
        for s in self.states:
            if kinds and s.get('kind') not in kinds: continue
            if who and s.get('who') not in who: continue
            tot += max(0.0, min(b, s['t1']) - max(a, s['t0']))
        return tot / max(1e-6, b - a)

    def seg(self, a, b):
        """素材档案里 [a, b] 这段的语义：情绪、意象（取重叠占这段 30% 以上的分段并起来）、能量（按重叠加权）、画质（取最差）。没有档案返回 None。"""
        if not self.prof: return None
        key = ('seg', round(a, 2), round(b, 2))
        if key in self._cache: return self._cache[key]
        ov = [(min(b, s_['t1']) - max(a, s_['t0']), s_) for s_ in self.prof.get('segments') or []]
        ov = [(w, s_) for w, s_ in ov if w > 0]
        out = None
        if ov:
            top = max(ov, key=lambda x: x[0])[1]
            big = [s_ for w, s_ in ov if w >= 0.3 * (b - a)] or [top]
            tot = sum(w for w, _ in ov)
            out = dict(mood=set().union(*[set(s_.get('mood') or []) for s_ in big]),
                       imagery=set().union(*[set(s_.get('imagery') or []) for s_ in big]),
                       energy=sum(w * s_.get('energy', 1) for w, s_ in ov) / tot,
                       quality=min(s_.get('quality', 2) for s_ in big),
                       place=top.get('place'), light=top.get('light'), shot=top.get('shot'), action=top.get('action', ''),
                       subject=top.get('subject'))
        self._cache[key] = out
        return out

    def fit(self, keys, a, b):
        """档案里 keys 这些包装在 [a, b] 的最高适配分和那一条：时间窗和 [a, b] 重叠过半，或关键时刻落在 [a, b] 里。"""
        best = (0, None)
        for f in (self.prof or {}).get('fits') or []:
            if f.get('pkg') not in keys: continue
            ov = min(b, f['t1']) - max(a, f['t0'])
            inside = f.get('at') is not None and a - 0.05 <= f['at'] <= b + 0.05
            if not (inside or ov >= 0.5 * max(0.1, min(b - a, f['t1'] - f['t0']))): continue
            if f['score'] > best[0]: best = (f['score'], f)
        return best

    def cut_in(self, a, b):
        """[a, b] 里有没有素材自带的剪辑点、甩镜、变焦跳切（ingest 记的 jumps）。"""
        return any(a + 0.05 < t < b - 0.05 for t in self.c.get('jumps') or [])

    def vis(self, a, b):
        """plan.py 的画面分：和 [a, b] 重叠的高分片段里最高的分，没有就 0.5。"""
        sc = [w['score'] for w in self.wins if w['t0'] < b and w['t1'] > a]
        return max(sc) if sc else 0.5


def match_tier(cl, tier, a, b, ev_t=None):
    """一档需求在素材 cl 的 [a, b] 段（素材时间）满足多少（0-1），返回 (分, 说明)。ev_t：事件要落在的素材时刻。"""
    labels = tier.get('labels') or []
    if tier.get('text_has') and not any(k in cl.text for k in tier['text_has']): return 0.0, ''
    if tier.get('need_plane') and not cl.has_plane and not (set(GROUND) & cl.labels): return 0.0, ''
    if not labels:
        if tier.get('calm'):
            sh = cl.mean(cl.cam, a, b, 0.0) if len(cl.cam) else 0.0
            return max(0.2, 1.0 - sh / 0.5), '画面稳'
        return 1.0, ''
    ok, ar, boxes = cl.ok_arr(labels, tier.get('area'), tier.get('whole'), tier.get('count'))
    i0, i1 = cl.rng(a, b)
    frac = float(ok[i0:i1].mean()) if i1 > i0 else 0.0
    need = tier.get('frac', 0.5)
    why = ''
    kw = tier.get('kw')
    said = bool(set(labels) & cl.objects) or bool(kw and any(k in cl.text for k in kw))
    if frac >= need and kw and cl.note and not said:
        frac = 0.0                       # 索引认出来、看帧描述里完全没提：多半是误报（猫的镜头里认出电视、球场上认出车）
    if frac >= need:
        s = 0.7 + 0.3 * min(1.0, frac)
        lo = (tier.get('area') or (0.0, 1.0))[0]
        am = float(ar[i0:i1][ok[i0:i1]].mean()) if ok[i0:i1].any() else 0.0
        s *= 0.75 + 0.25 * min(1.0, am / max(lo * 4, 0.02))          # 同样满足时，物体越大越好（到下限 4 倍或画面 2% 封顶）
        bx = next((boxes[j] for j in range(i0, i1) if boxes[j]), None)
        why = bx[1] if bx else ''
    elif tier.get('notes') and labels and (set(labels) & cl.objects) and not (set(labels) & cl.labels):
        s = 0.45; why = next(iter(set(labels) & cl.objects)) + '（素材描述）'          # 索引没认出、看帧描述里有：给个弱分
    elif kw and said and not tier.get('count'):
        s = 0.4; why = '素材描述里有（' + '/'.join(k for k in kw if k in cl.text) + '）'
    elif tier.get('notes') == 'plane' and cl.has_plane:
        s = 0.5; why = '地面（素材描述）'
    elif tier.get('notes') == 'foreground' and cl.note.get('foreground'):
        s = 0.6; why = '前景（素材描述）'
    else:
        return 0.0, ''
    if tier.get('near'):
        nf = cl.near_frac(labels, tier['near'], a, b)
        if nf < 0.3: return 0.0, ''
    if tier.get('state'):
        st = tier['state']
        sf = cl.state_frac(st.get('kinds'), st.get('who'), a, b)
        if st.get('kinds') == ['still'] and not cl.states and len(cl.act):     # 没有状态段时按画面内运动量估
            sf = 1.0 if cl.mean(cl.act, a, b, 1.0) < 0.15 else 0.0
        if sf < 0.5: return 0.0, ''
        why += '·' + '/'.join(st.get('kinds') or ['状态对'])
    if tier.get('event'):
        ev = tier['event']; best = None
        for e in cl.events:
            if e.get('kind') not in ev['kinds']: continue
            if e['kind'] in ('hit', 'contact') and e.get('strength', 1.0) < 0.5: continue      # 粗网格光流的打击/接触在倒水、手上下动时会误报
            if ev.get('labels') and e.get('label') not in ev['labels']: continue
            d = abs(e['t'] - ev_t) if ev_t is not None else 0.0
            if best is None or d < best[0] - 0.05 or (abs(d - best[0]) <= 0.05 and e.get('strength', 0) > best[1].get('strength', 0)): best = (d, e)
        if best is None or best[0] > 0.35: return 0.0, ''
        e = best[1]
        s *= math.exp(-(best[0] / 0.2) ** 2) * (0.6 + 0.4 * min(1.0, e.get('strength', 0.5))) * (1.15 if e.get('with') else 1.0)
        why = f"{e.get('label')} {e['t']:.2f}s {dict(accelerate='突然加速', hit='被撞', stop='急停', contact='碰到', exit='出画', enter='入画').get(e['kind'], e['kind'])}" \
              + (f"（和 {e['with']}）" if e.get('with') else '')
    return s, why


# ======================================================================
# 编排
# ======================================================================
class Item:
    """一个包装实例：编号、来源（hook / effect / trans / cue）、所在镜头位、时间、模板原条目。"""
    def __init__(self, pid, src, slot_pos, t0, t1, spec):
        self.pid, self.src, self.pos, self.t0, self.t1, self.spec = pid, src, slot_pos, t0, t1, spec
        self.req = REQ.get(pid) if src != 'trans' else _trans_req(pid)
        self.final, self.tier, self.why = None, None, ''
        self.relwhy = {}
        self.ospec = None               # cue 挂成 D 轨道时：[(包装, 轨道参数), ...]

    def options(self):
        """先原包装，再按替换表的同类（转场没有同类，退回 FALLBACK）。"""
        if not self.req: return []
        if self.ospec: return [(pid, REQ[pid], 1.0 if i == 0 else 0.85) for i, (pid, _) in enumerate(self.ospec)]
        if self.carries_lyric():          # 带歌词的包装只退到斑马线、车道线上印歌词，不换成丢掉歌词的别的包装
            return [('D8', D8_LYRIC, 1.0)] if self.pid == 'D8' else [(self.pid, self.req, 1.0), ('D8', D8_LYRIC, 0.9)]
        out = [(self.pid, self.req, 1.0)]
        for a in self.req.get('alts', []):
            if a in REQ and a not in [o[0] for o in out]: out.append((a, REQ[a], 0.75))
        return out

    def carries_lyric(self):
        """这个包装在原片里承载歌词：叶面/卡片字（D9）、跑动踢出的字（D10/D11 kick）、地面印字（D8 歌词）。"""
        return self.src == 'effect' and (self.pid == 'D9' or (self.pid in ('D10', 'D11') and note_kind(self.spec) == 'kick')
                                         or (self.pid == 'D8' and '歌词' in (self.spec.get('note') or '') + (self.spec.get('target') or '')))


RENDER_HOOKS = {'title_3d'}


def collect_items(tpl):
    slots = tpl['slots']
    def pos_at(t): return next((j for j, s in enumerate(slots) if s['t0'] - 1e-6 <= t < s['t1'] - 1e-6), len(slots) - 1)
    items = []
    h = tpl.get('hook') or {}
    if h.get('type') in REQ and (h['type'] not in RENDER_HOOKS or h.get('anchor')):
        items.append(Item(h['type'], 'hook', pos_at(h.get('t0', 0)), h.get('t0', 0), h.get('t1', 0), h))
    for j, s in enumerate(slots):
        for e in s.get('effects') or []:
            pid = e.get('id')
            if pid in REQ and pid != h.get('type'):
                t0 = e.get('t0', s['t0'])
                items.append(Item(pid, 'effect', pos_at(t0), t0, e.get('t1', s['t1']), e))
        tin = s.get('trans_in')
        if isinstance(tin, dict) and tin.get('id') and _trans_req(tin['id']):
            items.append(Item(tin['id'], 'trans', j, s['t0'], s['t0'], tin))
        cue = s.get('cue')
        if cue in CUE_D:
            it = Item(CUE_D[cue][0][0], 'cue', j, s['t0'], s['t1'], dict(cue=cue)); it.ospec = CUE_D[cue]; items.append(it)
        elif cue and 'cue:' + cue in REQ:
            if cue in CUE_NO_D: pass
            items.append(Item('cue:' + cue, 'cue', j, s['t0'], s['t1'], dict(cue=cue)))
    return items


def missing_items(tpl):
    """模板里记了、编排器和渲染器都不认识的包装：写进编排日志（status=missing），不再悄悄丢掉。
    镜头位 effects 里只认编排器的包装表（转场编号写在 effects 里也不会被画）；trans_in 认 transitions 的登记表。"""
    import transitions as tr
    out, hook = [], (tpl.get('hook') or {}).get('type')
    for j, s in enumerate(tpl['slots']):
        for e in s.get('effects') or []:
            if e.get('id') not in REQ and e.get('id') != hook:
                out.append(dict(id=e.get('id'), src='effect', slot=j, final=None, status='missing', pruned=None,
                                why=f"{e.get('id')} 代码没实现：{(e.get('note') or e.get('target') or '')[:60]}"))
        tin = s.get('trans_in')
        if isinstance(tin, dict) and tin.get('id') not in (None, 'hard', 'B23') and tin['id'] not in tr.REGISTRY:
            out.append(dict(id=tin['id'], src='trans', slot=j, final=None, status='missing', pruned=None,
                            why=f"{tin['id']} 转场代码没实现：{(tin.get('note') or '')[:60]}"))
        cue = s.get('cue')
        if cue and (cue in CUE_NO_D or (cue not in CUE_D and 'cue:' + cue not in REQ)):
            out.append(dict(id='cue:' + cue, src='cue', slot=j, final=None, status='missing', pruned=None,
                            why=CUE_NO_D.get(cue) or f'{cue} 代码没实现'))
    return out


# 选镜提示（want）→ 素材语义（footage_notes 的 kind / objects / subject 文本）的关键词表
WANT_KEYS = [
    (('猫', '狗', '动物', '宠物', '鹿', '牛', '熊'), dict(kind={'pet'}, objects={'cat', 'dog', 'cow'}, words=('猫', '狗', '鹿', '牛'))),
    (('人', '女生', '男生', '情侣', '跳舞', '舞', '骑车', '小孩', '路人'), dict(kind={'person'}, objects={'person', 'face'}, words=('女生', '男生', '人'))),
    (('车', '火车', '电车', '的士', '公交', '巴士', '缆车'), dict(kind={'vehicle'}, objects=set(VEHICLES), words=('车',))),
    (('杯', '饮品', '奶茶', '咖啡', '酒', '瓶', '茶'), dict(kind={'food'}, objects=set(CUPS + BOTTLES + ALCOHOL), words=('杯', '咖啡', '茶', '瓶'))),
    (('手',), dict(kind=set(), objects={'hand'}, words=('手', '捶', '摸', '喂'))),
    (('天空', '云', '树', '山', '海边', '海面', '大海', '湖', '风景', '地标', '远景', '日落', '雪'), dict(kind={'scenery'}, objects={'tree', 'mountain', 'sea', 'building'}, words=('山', '海', '湖', '日落', '天'))),
    (('地面', '地上', '路面', '斑马线', '俯拍'), dict(kind=set(), objects=set(), words=('斑马线', '俯拍', '地'), plane=True)),
    (('灯',), dict(kind=set(), objects={'lamp', 'street lamp'}, words=('灯',))),
    (('海报', '壁画', '画框', '墙', '涂鸦', '金属板'), dict(kind={'object'}, objects={'poster', 'painting'}, words=('画', '墙', '雕'))),
    (('镜子', '凸面镜'), dict(kind=set(), objects={'mirror'}, words=('镜子', '凸面镜'))),
    (('花', '植物', '叶'), dict(kind=set(), objects={'flower', 'leaf', 'tree'}, words=('花', '叶', '植物'))),
    (('招牌', '路牌', '屏幕', 'LED'), dict(kind=set(), objects=set(SIGN_COVER + SIGN_LINES + SCREENS), words=('招牌', '路牌', '屏'))),
    (('水', '喷泉', '瀑布'), dict(kind=set(), objects={'sea', 'water'}, words=('水', '瀑布', '海'))),
    (('饮料', '易拉罐', '可乐', '甜品', '冰淇淋', '食物', '吃'), dict(kind={'food'}, objects=set(CUPS + BOTTLES) | {'food', 'ice cream', 'can'},
                                                         words=('饮', '喝', '奶', '汽水', '甜', '冰淇淋', '吃', '水果', '苹果', '柠檬'))),
    (('第一人称',), dict(kind={'pov_hand', 'pov_feet'}, objects=set(), words=('第一人称',), pov=True)),
    (('仰拍',), dict(kind=set(), objects=set(), words=('仰拍',))),
]


def want_match(want, cl):
    if not want: return 0.0, ''
    hit, tot, why = 0, 0, []
    for keys, sem in WANT_KEYS:
        if not any(k in want for k in keys): continue
        tot += 1
        ok = (cl.note.get('kind') in sem['kind']) or bool(sem['objects'] & (cl.objects | cl.labels)) \
            or any(w in str(cl.note.get('subject', '')) for w in sem['words']) or (sem.get('plane') and cl.has_plane) \
            or (sem.get('pov') and bool(cl.note.get('pov')))
        if ok: hit += 1; why.append(keys[0])
    return (hit / tot if tot else 0.0), '、'.join(why)


class Orchestra:
    def __init__(self, tpl, foot, notes, index, quiet=False, profile=None, scenes=None, tags=None, energy=None, usage=None):
        self.tpl, self.slots = tpl, tpl['slots']
        self.clips = {c['id']: Clip(c, index.get(c['id']), notes.get(c['id']), (profile or {}).get(c['id'])) for c in foot['clips']}
        self.items = collect_items(tpl)
        self.assign = {}            # 镜头位下标 → (clip, in)
        self.used = {}              # clip → [(a, b)]
        self.whys = {}
        self.quiet = quiet
        self.short = []
        self.ban = set()
        self.vlog = []
        self._vc = {}
        self.look = tpl.get('look') or {}
        g = same_source(foot, self.clips)
        sc = scenes or {}
        self.group = {c: sc.get(g[c], g[c]) for c in g}      # 同一场景（同地点同时段，scene_group.py）和同源 AI 镜头都算同一段素材
        self.tags = tags or {}
        self.lines = [self.line_at(j) for j in range(len(self.slots))]
        self.energy = energy or {}                         # 镜头位下标 → 这段音乐的能量 0-3
        self.usage = usage or {}                           # 批量验收：场景 → 其他片子已经用过几次
        self.first_body = next((j for j, s in enumerate(self.slots) if s['role'] != 'hook'), 0)
        self.last_body = max(j for j, s in enumerate(self.slots) if not (isinstance(s.get('trans_in'), dict) and s['trans_in'].get('id') == 'B23'))
        self.pl = {}                                       # 镜头位下标 → 选中素材的（地点, 光线）

    def line_at(self, j):
        """这个镜头位正在唱的那句歌词（镜头位中点落在哪句），没有返回 None。"""
        s = self.slots[j]; mid = (s['t0'] + s['t1']) / 2
        for L in self.tags.get('lines') or []:
            if L['t0'] - 0.15 <= mid < L['t1'] + 0.15: return L
        return None

    def sem_score(self, pos, cl, tin, dur):
        """歌词意境 + 节奏 + 画质 + 成片走向 + 画面别太像 + 批量错开，返回 (分, 说明)。没有档案的素材不加不减。"""
        sg = cl.seg(tin, tin + dur)
        if sg is None: return 0.0, ''
        sc, why = 0.0, []
        q = sg['quality']
        sc += {3: 0.35, 2: 0.0, 1: -0.9}.get(q, -1.5)          # 1 分是看帧时判的「勉强能用」（偏暗、偏糊、被挡），0 分的在 ranked 里直接排除
        line = self.lines[pos]
        src = line or self.tags.get('theme')
        if src:
            w = 1.0 if line else 0.5
            im = sg['imagery'] & set(src.get('imagery') or []); md = sg['mood'] & set(src.get('mood') or [])
            sc += w * (0.45 * min(2, len(im)) + 0.35 * min(1, len(md)))
            if im or md: why.append((f'唱「{line["text"]}」' if line else '整首歌的情绪') + '，画面对上' + '、'.join(sorted(im) + sorted(md)))
        if pos in self.energy:
            sc -= 0.3 * abs(self.energy[pos] - sg['energy'])
        if pos == self.last_body and sg['imagery'] & CLOSING:
            sc += 0.4; why.append('收尾镜头（' + '、'.join(sorted(sg['imagery'] & CLOSING)) + '）')
        if pos == self.first_body and (sg['shot'] in OPENING_SHOT or q >= 3): sc += 0.25
        # 同一条片子里画面别太像：地点类型 + 光线一样的轻扣；主体一样、意象又大半重合的（两段吃草的牛、两段日落海边）重扣
        same = sum(1 for j, pl in self.pl.items() if j != pos and pl[:2] == (sg['place'], sg['light']))
        sc -= 0.15 * min(4, same)
        im = sg['imagery'] - {'天空', '阳光', '云'}
        look = sum(1 for j, pl in self.pl.items() if j != pos and pl[2] == sg['subject'] and im and pl[3]
                   and len(im & pl[3]) / len(im | pl[3]) >= 0.4)
        sc -= 1.0 * look
        # 相邻两镜地点类型、光线、主体都一样（连着两段人影、两段雨夜街道），观众会觉得是同一个镜头拖长了
        sc -= 0.5 * sum(1 for j in (pos - 1, pos + 1) if j in self.pl and self.pl[j][:3] == (sg['place'], sg['light'], sg['subject']))
        if sg['subject'] in ('猫', '狗', '其他动物'):          # 相邻两镜都是同一种动物，观众会当成同一只的重复镜头
            sc -= 0.8 * sum(1 for j in (pos - 1, pos + 1) if j in self.pl and self.pl[j][2] == sg['subject'])
        # 批量剪多条：别的片子用过的场景扣分；同一段素材再扣一次，让同一场景里的其他镜头轮换上场
        sc -= 0.35 * self.usage.get(self.group.get(cl.id, cl.id), 0) + 0.35 * self.usage.get('clip:' + cl.id, 0)
        return sc, '；'.join(why)

    def prof_factor(self, it, req, rel, cl, a, b):
        """素材档案对这个包装的折扣：GATED 包装档案不到 2 分 → 0（不挂），3 分 1.0、2 分 0.8；其他包装档案 ≥ 2 分加 15%。"""
        pid = it.pid if it.src == 'trans' else PID_OF.get(id(req), it.pid)
        key = prof_key(pid, rel)
        if not key or not cl.prof: return 1.0, ''
        sc, f = cl.fit({key}, a, b)
        fw = f'（档案 {sc} 分：{str(f.get("why", ""))[:30]}）' if f else ''
        if key in EVENT_GATED and sc < 2:              # 代码算出的真实打击（被人 / 动物撞飞、打中）本身就是动机，看帧时漏判的也认
            ev = [e for e in cl.events if e.get('kind') in ('hit', 'accelerate') and e.get('with') and e.get('strength', 0) >= 0.7
                  and a - 0.05 <= e['t'] <= b + 0.05 and (key != 'A6' or e.get('label') in PROPS)]
            if ev:
                e = max(ev, key=lambda e: e['strength'])
                return 0.85, f'（识别到 {e["label"]} {e["t"]:.1f}s 被 {e["with"]} 撞）'
        if key in GATED:
            return (0.0, '') if sc < 2 else ((1.0 if sc >= 3 else 0.8), fw)
        return (1.15, fw) if sc >= 2 else (1.0, '')

    # ---------- 一个包装（某个选项）在某个镜头位、某素材、某入点的满足度 ----------
    def item_rel_span(self, it, rel, pos, tin):
        """包装 rel 镜头位要求出现的素材时间段 [a, b] 和事件要落的素材时刻（相对包装 t0 的 at）。"""
        s = self.slots[pos]; dur = s['dur']
        a, b = tin, tin + dur
        if rel == 0 and it.src in ('hook', 'effect', 'cue'):
            a = tin + max(0.0, it.t0 - s['t0']); b = tin + max(a - tin + 0.2, min(dur, it.t1 - s['t0']))
        return a, b

    def need_sat(self, it, req, rel, pos, cl, tin):
        """返回 (分 0-1, 档说明, 档下标)。"""
        need = req['rel'].get(rel)
        if need is None: return 1.0, '', -1
        s = self.slots[pos]; dur = s['dur']
        a, b = self.item_rel_span(it, rel, pos, tin)
        best = (0.0, '', None)
        pf, pwhy = self.prof_factor(it, req, rel, cl, a, b)
        if pf <= 0: return best
        for ti, tier in enumerate(need['tiers']):
            if tier.get('when') and tier['when'] not in str(it.spec.get('target', '')) + str(it.spec.get('note', '')): continue
            span = tier.get('span')
            aa, bb = a, b
            if span == 'head': aa, bb = tin, tin + min(0.5, dur)
            elif span == 'tail': aa, bb = tin + max(0.0, dur - 0.5), tin + dur
            ev_t = None
            if tier.get('event'):
                ev_t = tin + max(0.0, it.t0 - s['t0']) + tier['event']['at'] if rel == 0 else None
                if span == 'pre': aa, bb = max(tin, ev_t - 0.5), ev_t     # 起飞前要完整在画内
            elif span == 'pre': aa, bb = tin, tin + min(dur, 0.6)
            if bb > cl.dur + 0.05: continue
            sc, why = match_tier(cl, tier, aa, bb, ev_t)
            sc *= tier['q'] * pf
            if sc > best[0]: best = (sc, tier['zh'] + (f'（{why}）' if why else '') + pwhy, ti)
        if best[0] <= 0 and rel == 0 and pf >= 0.8 and pwhy.startswith('（档案') and not any(t_.get('text_has') for t_ in need['tiers']):
            # （要求素材描述里写明某样东西的需求不走这条兜底：地面印歌词要斑马线，档案说「草地平整可印字」不算）
            # 看帧的 Agent 判了 ≥ 2 分、3fps 的便宜识别没认出来（物体被手挡、小、角度怪）：先按档案给分，入选时 best_for 用渲染同款识别复核
            t0 = next((t_ for t_ in need['tiers'] if not t_.get('event')), need['tiers'][0])
            best = (0.9 * pf, t0['zh'] + '（按素材档案）' + pwhy, need['tiers'].index(t0))
        return best

    def option_sat(self, it, req, pos, cl, tin):
        """这个选项在当前镜头位（只看 pos 对应的 rel）满足多少；硬需求不满足返回 0。"""
        rel = pos - it.pos
        if rel not in req['rel']: return 1.0, '', -1
        sc, why, ti = self.need_sat(it, req, rel, pos, cl, tin)
        return sc, why, ti

    # ---------- 候选入点 ----------
    def in_points(self, cl, pos, extra_items):
        s = self.slots[pos]; dur = s['dur']
        hi = cl.dur - dur - 0.1
        if hi < 0: return [0.0]
        step = 1 / 3 if cl.dur < 30 else 0.5
        pts = list(np.arange(0.0, hi + 1e-6, step))
        for it in extra_items:                       # 事件反推入点：事件时刻 − 拍点
            for _, req, _ in it.options():
                need = req['rel'].get(pos - it.pos)
                if not need: continue
                for tier in need['tiers']:
                    ev = tier.get('event')
                    if not ev: continue
                    off = max(0.0, it.t0 - s['t0']) + ev['at']
                    for e in cl.events:
                        if e.get('kind') in ev['kinds'] and (not ev.get('labels') or e.get('label') in ev['labels']):
                            t = e['t'] - off
                            if 0 <= t <= hi: pts.append(round(t, 3))
        for it in extra_items:                       # 档案反推入点：适配的关键时刻（打中、被踢飞）落在包装开始后一点，或适配时间窗从包装开始处起
            for pid, req, _ in it.options():
                rel = pos - it.pos
                if rel not in req['rel']: continue
                key = prof_key(pid, rel)
                off = max(0.0, it.t0 - s['t0']) if rel == 0 else 0.0
                ev_at = next((t_['event']['at'] for t_ in req['rel'][rel]['tiers'] if t_.get('event')), 0.15)
                for f in (cl.prof or {}).get('fits') or []:
                    if f.get('pkg') != key or f.get('score', 0) < 2: continue
                    for t in ([f['at'] - off - ev_at] if f.get('at') is not None else []) + [f['t0'] - off]:
                        if 0 <= t <= hi: pts.append(round(t, 3))
        return sorted(set(round(p, 3) for p in pts))

    MAX_USE = 1                     # 用户硬规则：一条片子里每段素材只用一次（zoom 三连推近、B23 首尾循环算同一个镜头）

    def free(self, cid, a, b, pos):
        g = self.group.get(cid, cid)
        if sum(len(self.used.get(c, [])) for c, gg in self.group.items() if gg == g) >= self.MAX_USE: return False
        for j in (pos - 1, pos + 1):
            if j in self.assign and self.assign[j][0] == cid: return False
        return all(b <= u0 or a >= u1 for u0, u1 in self.used.get(cid, []))

    def items_at(self, pos):
        out = []
        for it in self.items:
            if not it.req: continue
            for _, req, _ in it.options():
                if (pos - it.pos) in req['rel']: out.append(it); break
        return out

    def score(self, pos, cl, tin, items, fixed=None):
        """一个候选的总分和各包装的最佳选项。fixed：开场已定型的包装 → 只看定好的那个选项。"""
        s = self.slots[pos]; dur = s['dur']
        sc = 1.0 * cl.vis(tin, tin + dur)
        wm, wwhy = want_match(s.get('want') or '', cl)
        # 选镜提示写的是原片画面，有素材档案和歌词意境时只当弱参考；提示里写明「歌词唱到」的是歌词点名的画面（唱可乐配饮料），必须对上
        sc += (1.4 if '歌词唱到' in (s.get('want') or '') else 0.5 if cl.prof else 0.6) * wm
        if self.tpl.get('prefer_pov') and (cl.note.get('pov') or cl.note.get('kind') in ('pov_hand', 'pov_feet')):
            sc += 0.9; wwhy = '、'.join(x for x in (wwhy, '第一人称') if x)
        gm = cl.note.get('good_moments') or []
        if any(abs(g - (tin + dur / 2)) < max(1.0, dur) for g in gm): sc += 0.12
        if s['role'] in ('burst', 'card') and len(cl.cam): sc -= 0.3 * min(2.0, cl.mean(cl.cam, tin, tin + dur) / 0.3)
        sc -= 0.8 * len(self.used.get(cl.id, []))
        sc += self.sem_score(pos, cl, tin, dur)[0]
        rv = getattr(self, 'reserve', {}).get(self.group.get(cl.id, cl.id))
        if rv and pos not in rv and any(j not in self.assign for j in rv): sc -= 1.0
        picks = {}
        for it in items:
            opts = it.options()
            if fixed and it in fixed: opts = [o for o in opts if o[0] == fixed[it]]
            best = (0.0, None, '', -1)
            for pid, req, disc in opts:
                v, why, ti = self.option_sat(it, req, pos, cl, tin)
                v *= disc
                if v > best[0]: best = (v, pid, why, ti)
            w = (it.req or {}).get('weight', 1.0) * (1.5 if it.src == 'hook' else 1.0)
            sc += w * best[0] + (0.5 * w if best[1] == it.pid and best[0] > 0 else 0.0)     # 原片原包装做得出来时明显优先于换同类
            picks[it] = best
        return sc, picks, wwhy

    def ranked(self, pos, items, fixed=None, need_hard=None, k=6):
        """每段素材取最好的入点，按分数排，返回前 k 个 (分, 素材, 入点, 各包装最佳选项, 语义说明)。"""
        s = self.slots[pos]; dur = s['dur']
        span, zoom = self.zoom_need(pos)
        per, soft = {}, {}
        for cl in self.clips.values():
            if (pos, cl.id) in self.ban: continue
            for tin in self.in_points(cl, pos, items):
                if not self.free(cl.id, tin, tin + dur, pos): continue
                sc, picks, wwhy = self.score(pos, cl, tin, items, fixed)
                if need_hard and any(picks[it][0] <= 0 for it in need_hard): continue
                if cl.dur < dur + 0.1: sc -= 1.0          # 素材比镜头位短：尽量不用
                # 用户硬规则：成片里不能糊。放大到这个位要的倍数后超过 BLUR_MAX 的不用；不糊的里面越清楚越好（清楚的才留得出运镜推近的余量）
                b = sharpness.out_blur(cl.c, tin, tin + span, zoom)
                if b is not None: sc -= 1.5 * max(0.0, b - 0.75)
                # 素材拍摄时压过曝光、成片不再提亮：太暗的镜头成片里接近黑屏，越暗扣得越多，暗到看不清的和糊的一样只在没得选时用
                lu = sharpness.luma(cl.c, tin, tin + dur)
                if lu is not None: sc -= 0.04 * max(0.0, DARK_LUMA - lu)
                # 素材本身带剪辑点或甩镜（快剪合集、横甩）：这个位会中途跳画面，不用
                sg = cl.seg(tin, tin + dur)
                bad = (b is not None and b > sharpness.BLUR_MAX) or (lu is not None and lu < BLACK_LUMA) or cl.cut_in(tin, tin + span) \
                    or (sg is not None and sg['quality'] <= 0)
                bucket = soft if bad else per
                if cl.id not in bucket or sc > bucket[cl.id][0]: bucket[cl.id] = (sc, cl, tin, picks, wwhy)
        if not per and soft: self.vlog.append(f"#{s['i']} 没有不糊、不黑、不跳画面的素材能满足，退用剩下的")
        return sorted((per or soft).values(), key=lambda x: -x[0])[:k]

    def zoom_need(self, pos):
        """这个位要用多长一段素材、最大放大几倍：跳切推近链的第一个位要撑住整条链（同素材逐级放大到 1.3、1.7 倍）。"""
        s = self.slots[pos]
        if s['role'] != 'zoom' or (pos > 0 and self.slots[pos - 1]['role'] == 'zoom'): return s['dur'], 1.0
        j = pos
        while j + 1 < len(self.slots) and self.slots[j + 1]['role'] == 'zoom': j += 1
        return sum(self.slots[q]['dur'] for q in range(pos, j + 1)), ZOOM_CHAIN[min(j - pos, 2)]

    def best_for(self, pos, items, fixed=None, need_hard=None):
        """排名靠前的候选逐个用渲染同款识别复核，第一个复核通过的入选；都不过就取第一名（之后由 resolve 换包装或不挂）。"""
        rk = self.ranked(pos, items, fixed, need_hard)
        if not rk: return None
        for c in rk:
            bad = [(it, pid) for it, (v, pid, _, _) in c[3].items() if pid and v > 0 and not self.verify(pid, it, pos, c[1], c[2])]
            if not bad: return c
            self.vlog.append(f"#{self.slots[pos]['i']} {c[1].id}@{c[2]:.2f} 复核不过：" + '、'.join(f'{pid} {pkg_name(pid)}' for _, pid in bad) + '，换下一个候选')
        return rk[0]

    # ---------- 入选复核：和渲染同款的识别（同样的词表 + 阈值，抽 3 帧跑 layers.detect_frames） ----------
    VREL = {'A5': 1}

    def _frames(self, cl, a, b, n=3):
        import render
        key = (cl.id, round(a, 2), round(b, 2), n)
        if key not in self._vc:          # 一次解码整段（第一帧就是 a），再均匀取 n 帧
            allf = render.decode_slot(cl.c, a, max(n, int(round((b - a) * FPS))), [0.5, 0.45], 1.0, self.look, 540, 720)
            self._vc[key] = [allf[int(i * (len(allf) - 1) / max(1, n - 1))] for i in range(n)]
        return self._vc[key]

    def verify(self, pid, it, pos, cl, tin):
        """这个包装放在 cl@tin 上，渲染时能不能找到它要的东西。识别环境不可用时一律放行。"""
        import layers, perceive
        if (pid not in VERIFY and pid not in FEASIBLE) or not perceive.available(): return True
        if pos - it.pos != self.VREL.get(pid, 0): return True
        hk = next((h for h in self.items if h.src == 'hook'), None)
        if pid == 'D8' and hk and hk.final == 'A5' and pos == hk.pos: return True     # A5 开场自己把橘子贴地，D8 在这一镜不画
        key = ('v', pid, cl.id, round(tin, 2), pos)
        if key in self._vc: return self._vc[key]
        a, b = self.item_rel_span(it, pos - it.pos, pos, tin)
        if pid == 'A6': a, b = tin, tin + KICK_AT
        if pid in FEASIBLE:             # 这几种包装直接调渲染时 slot_ready 用的同一个判断函数，按 5 帧/秒取这段帧
            fr = self._frames(cl, a, max(b, a + 0.1), n=int(np.clip((b - a) * 5, 3, 12)))
            sp = dict(it.spec if pid == it.pid else {}, id=pid, t0=it.t0, t1=it.t1)
            if it.carries_lyric() and pid == 'D8': sp['mode'] = 'lyric'
            try: ok, why = FEASIBLE[pid](fr, sp, self.tpl)
            except Exception as e:
                print(f'复核 {pid} 出错，放行：{e}', flush=True); ok, why = True, ''
            if not ok: self.vlog.append(f"#{self.slots[pos]['i']} {cl.id}@{tin:.2f} {pid}：{why}")
            self._vc[key] = bool(ok)
            return bool(ok)
        fr = self._frames(cl, a, max(b, a + 0.1))
        try: ok = VERIFY[pid](fr, layers)
        except Exception as e:
            print(f'复核 {pid} 出错，放行：{e}', flush=True); ok = True
        self._vc[key] = bool(ok)
        return bool(ok)

    def verify_item(self, pid, it):
        rel = self.VREL.get(pid, 0); pos = it.pos + rel
        if pos not in self.assign: return True
        cid, tin = self.assign[pos]
        return self.verify(pid, it, pos, self.clips[cid], tin)

    def take(self, pos, cl, tin):
        dur = self.slots[pos]['dur']
        self.assign[pos] = (cl.id, round(float(tin), 3))
        self.used.setdefault(cl.id, []).append((tin - 0.15, tin + dur + 0.15))
        sg = cl.seg(tin, tin + dur)
        if sg: self.pl[pos] = (sg['place'], sg['light'], sg['subject'], frozenset(sg['imagery'] - {'天空', '阳光', '云'}))

    # ---------- 开场：整体定型 ----------
    def plan_hook(self):
        hook = next((it for it in self.items if it.src == 'hook'), None)
        if not hook: return
        for pid, req, disc in hook.options():
            saved = (dict(self.assign), {k: list(v) for k, v in self.used.items()}, dict(self.pl))
            ok, notes = True, {}
            for rel in sorted(req['rel']):
                pos = hook.pos + rel
                if pos >= len(self.slots) or pos < 0: continue
                hard = req['rel'][rel].get('hard')
                b = self.best_for(pos, self.items_at(pos), fixed={hook: pid}, need_hard=[hook] if hard else None)
                if b is None or (hard and not self.verify(pid, hook, pos, b[1], b[2])):
                    ok = False; break
                self.take(pos, b[1], b[2]); notes[pos] = b
            if ok:
                hook.final = pid
                if pid != hook.pid:
                    hook.why = f'开场 {hook.pid} {pkg_name(hook.pid)} 没有素材满足（{self._fail_reason(hook.req)}），换成 {pid} {pkg_name(pid)}'
                self._hook_notes = notes
                return
            self.assign, self.used, self.pl = saved
        hook.final = None
        hook.why = f'开场 {hook.pid} {pkg_name(hook.pid)} 和同类都找不到素材，不挂（只放模板的普通开场画面）'

    def _fail_reason(self, req, soft=False):
        z = [t['zh'] for n in req['rel'].values() if n.get('hard') or soft for t in n['tiers'][:2]]
        return '要' + ' / '.join(z)

    # ---------- 主流程 ----------
    def run(self):
        self._hook_notes = {}
        self.plan_hook()
        hook = next((it for it in self.items if it.src == 'hook'), None)
        fixed = {hook: hook.final} if hook and hook.final else {}
        # 跳切推近位：连续 zoom 位只排第一个，后面的照搬（逐级放大）
        chain_follow = set()
        for j, s in enumerate(self.slots):
            if s['role'] == 'zoom' and j > 0 and self.slots[j - 1]['role'] == 'zoom': chain_follow.add(j)
        loop = {j for j, s in enumerate(self.slots) if isinstance(s.get('trans_in'), dict) and s['trans_in'].get('id') == 'B23'}
        rest = [j for j in range(len(self.slots)) if j not in self.assign and j not in chain_follow and j not in loop]
        # 难度：只看硬需求，有几段素材能满足
        def difficulty(j):
            its = [it for it in self.items_at(j) if it is not hook]
            hard = [it for it in its if any((j - it.pos) in r['rel'] and r['rel'][j - it.pos].get('hard') for _, r, _ in it.options())]
            if not hard: return (2, 0, j)
            n = 0
            keys = {prof_key(it.pid, j - it.pos) for it in hard} & GATED
            for cl in self.clips.values():
                if len(cl.t) == 0: continue
                if keys and all(any(f.get('pkg') == k and f.get('score', 0) >= 2 for f in (cl.prof or {}).get('fits') or []) for k in keys):
                    n += 1; continue                                    # 档案判了合适的素材直接算一个候选（抽样入点可能正好错过它的时间窗）
                for tin in self.in_points(cl, j, hard)[::3]:
                    _, picks, _ = self.score(j, cl, tin, hard, fixed={it: it.pid for it in hard if it.req and it.src != 'trans' and it.pid in REQ})
                    if all(picks[it][0] >= 0.4 for it in hard): n += 1; break     # 只算像样的档（整个画面当屏幕这类兜底不算）
            return (0 if n else 1, n, j)
        rest.sort(key=difficulty)
        # 稀缺素材预留：原片包装（要贴在具体东西上的）只有 ≤ 3 个场景做得出来时，这些场景留给它，别的镜头位用了要扣分
        self.reserve = {}
        for j in rest:
            for it in self.items_at(j):
                key = prof_key(it.pid, j - it.pos) if it.src != 'hook' else None
                if key not in GATED: continue
                ok = []
                for c in self.clips.values():
                    fs = [f for f in (c.prof or {}).get('fits') or [] if f.get('pkg') == key and f.get('score', 0) >= 2]
                    if fs: ok.append((c, fs))
                if len(ok) <= 6 and j - it.pos == 0 and it.req:      # 候选不多时按渲染同款识别复核一遍，复核不过的不算
                    off = max(0.0, it.t0 - self.slots[j]['t0'])
                    ok = [(c, fs) for c, fs in ok if any(self.verify(it.pid, it, j, c, min(max(0.0, f['t0'] - off), max(0.0, c.dur - self.slots[j]['dur'] - 0.1)))
                                                         for f in fs[:2])]
                scn = {self.group.get(c.id, c.id) for c, _ in ok}
                if 0 < len(scn) <= 3:
                    for g in scn: self.reserve.setdefault(g, set()).add(j)
        for j in rest:
            its = self.items_at(j)
            b = self.best_for(j, its, fixed=fixed)
            if b is None:                              # 时间都被占了：放宽相邻限制以外的重叠
                print(f'⚠️ 素材段数不够：镜头位 #{self.slots[j]["i"]} 没有没用过的素材，只能重复取材——建议补拍或换镜头位少的模板', flush=True)
                self.short.append(j)
                nb = {self.assign[k][0] for k in (j - 1, j + 1) if k in self.assign}
                cl = min((c for c in self.clips.values() if c.id not in nb), key=lambda c: (len(self.used.get(c.id, [])), -c.dur))
                tin = max([u1 for _, u1 in self.used.get(cl.id, [])] + [0.0])
                self.take(j, cl, tin if tin + self.slots[j]['dur'] <= cl.dur else 0.0); continue
            self.take(j, b[1], b[2])
        for j in sorted(loop):                       # B23 首尾循环：渲染时改用开头镜头入点之前的画面，这里先写开头那段素材
            self.assign[j] = self.assign[0]
        for j in sorted(chain_follow):                # 跳切推近：同一段素材接着上一镜往下播（时间不倒回去），画面逐级放大
            cid, tin = self.assign[j - 1]
            self.assign[j] = (cid, round(min(tin + self.slots[j - 1]['dur'], max(0.0, self.clips[cid].dur - self.slots[j]['dur'] - 0.05)), 3))
        self.resolve()
        self.prune()
        self.relocate()
        self.hook_prop()

    def hook_prop(self):
        """A6：把编排时找到的起飞物体和起飞时刻写进 hook（kick = 镜内起飞秒数，wild.py 已读；prop_box / prop_label 供渲染直接用）。"""
        hk = next((h for h in self.items if h.src == 'hook'), None)
        if not hk or hk.final != 'A6' or hk.pos not in self.assign: return
        cid, tin = self.assign[hk.pos]; cl = self.clips[cid]
        target = tin + KICK_AT; best = None
        for tr in (cl.idx or {}).get('tracks') or []:
            if tr.get('label') not in PROPS: continue
            for e in tr.get('events') or []:
                if e['kind'] in ('accelerate', 'hit', 'contact', 'exit', 'stop') and abs(e['t'] - target) <= 0.35:
                    if best is None or abs(e['t'] - target) < best[0]: best = (abs(e['t'] - target), tr, e)
        if not best: return
        _, tr, e = best
        ts = tr.get('t') or []; bx = tr.get('box') or []
        j = min(range(len(ts)), key=lambda k: abs(ts[k] - (e['t'] - 0.2))) if ts else None
        hk.prop = dict(kick=round(e['t'] - tin, 3), prop_label=tr['label'])
        if j is not None and j < len(bx): hk.prop['prop_box'] = [round(v, 4) for v in bx[j]]
        # 本镜第一帧的物体框：渲染端 A6 在第一帧给框逐帧抠物体，物体那时就在画面里才给
        j0 = min(range(len(ts)), key=lambda k: abs(ts[k] - tin)) if ts else None
        if j0 is not None and j0 < len(bx) and abs(ts[j0] - tin) <= 0.2: hk.prop['prop_box0'] = [round(v, 4) for v in bx[j0]]

    # ---------- 选定素材后：每个包装取最好的档或同类，记理由 ----------
    def resolve(self):
        for it in self.items:
            if not it.req: continue
            if it.src == 'hook':
                if it.final:
                    req = REQ[it.final]; parts = []
                    for rel in sorted(req['rel']):
                        pos = it.pos + rel
                        if pos not in self.assign: continue
                        cl = self.clips[self.assign[pos][0]]
                        v, why, ti = self.need_sat(it, req, rel, pos, cl, self.assign[pos][1])
                        if why: parts.append(f'第{rel + 1}镜{why}'); it.relwhy[pos] = f'开场 {it.final} 第{rel + 1}镜：{why}'
                        if rel == 0 or req['rel'][rel].get('hard'): it.tier = why
                    it.why = (it.why + '；' if it.why else '') + '；'.join(parts)
                continue
            if it.pid.startswith('cue:') and it.pid[4:] in CUE_NO_D:
                it.final = None; it.why = f"cue {it.pid[4:]}：{CUE_NO_D[it.pid[4:]]}"; continue
            # 一般包装：看它覆盖的每个镜头位，硬需求全满足才算
            best = None
            for pid, req, disc in it.options():
                if pid != it.pid and pid[0] in 'ACD':                       # 换同类时要换得播完：剩余时长不够的同类不考虑
                    if MIN_DUR.get(pid, 0) > min(it.t1, self.slots[it.pos]['t1']) - it.t0 + 0.02: continue
                tot, whys, ok = 0.0, [], True
                for rel, need in req['rel'].items():
                    pos = it.pos + rel
                    if pos < 0 or pos >= len(self.slots) or pos not in self.assign: continue
                    cl = self.clips[self.assign[pos][0]]
                    v, why, ti = self.need_sat(it, req, rel, pos, cl, self.assign[pos][1])
                    if need.get('hard') and v <= 0: ok = False; break
                    tot += v; whys.append(why)
                if not ok: continue
                if not self.verify_item(pid, it):
                    whys.append('复核不过'); continue
                v = tot * disc
                if best is None or v > best[0]: best = (v, pid, '；'.join(w for w in whys if w))
            if best is None:
                it.final = None
                fb = it.req.get('fallback') if it.src == 'trans' else None
                if it.src == 'trans':
                    it.final = None
                    it.why = f'转场 {it.pid} {pkg_name(it.pid)} 要的主体素材里没有，退回 {fb[0] if fb else "硬切"}'
                else:
                    alts = '、'.join(f'{a} {pkg_name(a)}' for a in it.req.get('alts', []))
                    it.why = f'{it.pid} {pkg_name(it.pid)} 不挂：{self._fail_reason(it.req)}，' + (f'同类（{alts}）也没有素材满足' if alts else '没有同类可换')
            else:
                it.final = best[1]; it.tier = best[2]
                if best[1] != it.pid:
                    it.why = f'{it.pid} {pkg_name(it.pid)} → 换成 {best[1]} {pkg_name(best[1])}：原包装要的东西这段没有，这段{best[2]}'
                elif best[0] <= 0:
                    it.why = f'{it.pid} {pkg_name(it.pid)}：没挑到理想素材（{self._fail_reason(it.req, soft=True)}），照挂'
                else:
                    it.why = f'{it.pid} {pkg_name(it.pid)}：{best[2]}' if best[2] else f'{it.pid} {pkg_name(it.pid)}'

    # ---------- 写计划 ----------
    # ---------- 播得完 + 不过密：按原片的包装密度和每个镜头位的时长删包装 ----------
    def prune(self):
        import effects as fx, openers as op
        tpl, slots = self.tpl, self.slots
        def prio(it):
            if it.src == 'hook': return 4
            if it.src == 'effect': return 3 if it.final == it.pid else 2
            return 1
        def active(it): return it.src not in ('trans',) and it.final and not it.final.startswith('cue:') and (it.final in fx.REGISTRY or it.final in op.REGISTRY)
        def drop(it, why):
            it.why = f'{it.final} {pkg_name(it.final)} 不挂：{why}' + (f'（原定 {it.pid}）' if it.final != it.pid else '')
            it.final = None; it.pruned = why.split('：')[0]
        # 1 播得完：非开场包装裁到它开始的那个镜头位结束；剩余时长 < MIN_DUR 就不挂
        for it in self.items:
            if not active(it) or it.src == 'hook' or it.final.startswith('A'): continue     # 开场类轨道按设计跨镜头
            s = slots[it.pos]
            span0 = it.t1 - it.t0
            it.t1 = min(it.t1, s['t1'])
            span = it.t1 - it.t0
            need = MIN_DUR.get(it.final, 0.3)
            if span < need - 0.02:
                if prio(it) >= 3 and (span >= span0 - 0.02 or span >= 0.8 * need): continue      # 原片原位、原片就是这么长：照原片
                drop(it, f'播不完：这个位只剩 {span:.2f} 秒，完整播完要 {need:.2f} 秒')
        # 转场 + 镜内包装挤在一个镜头位里：总时长超过镜头位就砍不是原片原位的包装
        tin = {}
        for j, s in enumerate(slots):
            ts = s.get('trans_in') if isinstance(s.get('trans_in'), dict) else None
            t_it = next((it for it in self.items if it.src == 'trans' and it.pos == j), None)
            if t_it and not t_it.final and t_it.req.get('fallback'):
                fb = t_it.req['fallback']; ts = dict(id=fb[0], frames=fb[1] or 8)
            tin[j] = ts
        self.tin_spec = tin
        for j, s in enumerate(slots):
            head = trans_span(tin.get(j))[1]
            tail = trans_span(tin.get(j + 1))[0] if j + 1 < len(slots) else 0.0
            for it in self.items:
                if not active(it) or it.src == 'hook' or it.final.startswith('A') or it.pos != j or prio(it) >= 3: continue
                if head + tail + (it.t1 - it.t0) > s['dur'] + 0.02:
                    drop(it, f'播不完：转场占 {head + tail:.2f} 秒，加上包装 {it.t1 - it.t0:.2f} 秒超过镜头位 {s["dur"]:.2f} 秒')
        # 2 不过密：总数不超过原片（模板 hook + slot.effects 里实现了的 A/C/D 条目 + 第一批模板的 cue）
        orig = (1 if (tpl.get('hook') or {}).get('type') in op.REGISTRY else 0)
        orig_d = set()
        for j, s in enumerate(slots):
            for e in s.get('effects') or []:
                if e.get('id') in fx.REGISTRY or e.get('id') in op.REGISTRY:
                    if e.get('id') != (tpl.get('hook') or {}).get('type'): orig += 1
                    if str(e.get('id', '')).startswith('D'): orig_d.add(j)
            if s.get('cue') in CUE_D: orig += 1; orig_d.add(j)
        self.orig_n = orig
        live = sorted([it for it in self.items if active(it)], key=lambda it: (prio(it), -it.pos))
        while len(live) > orig:
            drop(live.pop(0), '过密：包装总数超过原片')
        # 同一种包装（同一个符号）一条片子里最多出现原片里的次数，原片少于 3 次的也允许 3 次：多的砍掉档案适配分低的
        def sym(it):
            return (it.final, self.final_variant(it))
        def orig_sym(it):
            if it.src == 'cue' and it.ospec: return (it.ospec[0][0], it.ospec[0][1].get(VARIANT_KEY.get(it.ospec[0][0])) or '')
            vk_ = VARIANT_KEY.get(it.pid)
            return (it.pid, (vk_ and it.spec.get(vk_)) or (it.pid in ('D10', 'D11') and note_kind(it.spec)) or '')
        ocount = {}
        for it in self.items:
            if it.src in ('effect', 'cue'): ocount[orig_sym(it)] = ocount.get(orig_sym(it), 0) + 1
        byid = {}
        for it in self.items:
            if active(it) and it.src != 'hook': byid.setdefault(sym(it), []).append(it)
        def fitsc(it):
            if it.pos not in self.assign: return 0
            cid, t_ = self.assign[it.pos]; s_ = slots[it.pos]
            return self.clips[cid].fit({it.final}, t_ + it.t0 - s_['t0'], t_ + it.t1 - s_['t0'])[0]
        for key, its in byid.items():
            # 同一种情绪符号（问号、汗滴……）原片用了几次就最多几次，原片没用过的最多 1 次（换挂来的符号一多，整条片子满屏问号）；其他包装最多 3 次
            cap = max(1, ocount.get(key, 0)) if key[0] in ('D10', 'D11') and key[1] else max(3, ocount.get(key, 0))
            for it in sorted(its, key=lambda x: (prio(x), fitsc(x)))[:max(0, len(its) - cap)]:
                drop(it, f'过密：{pkg_name(key[0])}{"（" + str(key[1]) + "）" if key[1] else ""}这条片子里已经有 {cap} 次')
        # 相邻两个镜头位都挂 D 类：原片不是这样连着的，只留优先级高的
        dpos = {}
        for it in self.items:
            if active(it) and it.final.startswith('D') and it.src != 'hook': dpos.setdefault(it.pos, []).append(it)
        for j in sorted(dpos):
            if j + 1 in dpos and dpos[j] and dpos[j + 1] and not (j in orig_d and j + 1 in orig_d):
                a_, b_ = max(dpos[j], key=prio), max(dpos[j + 1], key=prio)
                lose = a_ if prio(a_) < prio(b_) else b_
                drop(lose, '过密：相邻镜头位都挂物体包装，原片这里没有连着挂')
                dpos[lose.pos] = [x for x in dpos[lose.pos] if x is not lose]

    def final_variant(self, it, e=None):
        """这条包装最后画哪种符号 / 变体：模板写明的（cue 种类、note 里的字）照原片画；没写明的按素材档案判的真实动作来。"""
        vk = VARIANT_KEY.get(it.final)
        if not vk: return ''
        e = e if e is not None else ((dict(it.ospec).get(it.final) or {}) if it.ospec else dict(it.spec) if it.final == it.pid else {})
        fixed = e.get(vk) or (it.final == it.pid and note_variant(it.final, it.spec))
        if fixed: return fixed
        if it.pos not in self.assign: return ''
        cid, tin_ = self.assign[it.pos]; s_ = self.slots[it.pos]
        _, f = self.clips[cid].fit({it.final}, tin_ + it.t0 - s_['t0'], tin_ + it.t1 - s_['t0'])
        v_ = (f or {}).get('variant') or ''
        return '' if v_ == 'kick' and not e.get('text') else v_

    def relocate(self):
        """包装可以挪位：原位素材不适合而没挂上的 C/D 包装，挪到别的镜头位——那里的素材档案判了这个包装（或同类）≥ 2 分、
        识别认得出、扣掉转场后时长够它播完、不和别的物体包装挨着、不占开场；挪完总数仍不超过原片。"""
        import effects as fx, openers as op
        def active(it): return it.src != 'trans' and it.final and not str(it.final).startswith('cue:') and (it.final in fx.REGISTRY or it.final in op.REGISTRY)
        live = [it for it in self.items if active(it)]
        budget = getattr(self, 'orig_n', 0) - len(live)
        if budget <= 0: return
        hk = next((h for h in self.items if h.src == 'hook'), None)
        hook_pos = ({hk.pos} | {hk.pos + r for r in REQ[hk.final]['rel']}) if hk and hk.final else set()
        occupied = {it.pos for it in live}
        dpos = {it.pos for it in live if it.final.startswith('D')}
        follow = {j for j, s in enumerate(self.slots) if (s['role'] == 'zoom' and j > 0 and self.slots[j - 1]['role'] == 'zoom')
                  or (isinstance(s.get('trans_in'), dict) and s['trans_in'].get('id') == 'B23')}
        tin_spec = getattr(self, 'tin_spec', {})
        cands = [it for it in self.items if it.src in ('effect', 'cue') and not it.final and it.req and getattr(it, 'pruned', None) != '过密'
                 and not it.pid.startswith('cue:')]
        for it in sorted(cands, key=lambda x: x.pos):
            if budget <= 0: break
            best = None
            for pid, req, disc in it.options():
                if pid[0] not in 'CD' or list(req['rel']) != [0]: continue
                need = MIN_DUR.get(pid, 0.5)
                for j, s in enumerate(self.slots):
                    if j in occupied or j in hook_pos or j in follow or j not in self.assign: continue
                    if pid.startswith('D') and (j - 1 in dpos or j + 1 in dpos): continue
                    head = trans_span(tin_spec.get(j))[1]
                    tail = trans_span(tin_spec.get(j + 1))[0] if j + 1 < len(self.slots) else 0.0
                    if s['dur'] - head - tail < need - 0.02: continue
                    cid, tin = self.assign[j]; cl = self.clips[cid]
                    fs, f = cl.fit({pid}, tin + head, tin + s['dur'] - tail)
                    if fs < 2: continue
                    t0 = s['t0'] + head
                    t1 = min(s['t1'] - tail, t0 + max(need, it.t1 - it.t0))
                    spec = dict(it.spec) if pid == it.pid else dict(id=pid)
                    tmp = Item(pid, it.src, j, t0, t1, spec)
                    v, why, _ = self.need_sat(tmp, req, 0, j, cl, tin)
                    if v <= 0 or not self.verify(pid, tmp, j, cl, tin): continue
                    key = (fs, v * disc, -abs(j - it.pos))
                    if best is None or key > best[0]: best = (key, pid, j, t0, t1, why)
            if not best: continue
            _, pid, j, t0, t1, why = best
            old = self.slots[it.pos]['i']
            it.pos, it.t0, it.t1, it.final, it.tier, it.pruned = j, t0, t1, pid, why, None
            if pid != it.pid and it.ospec is None: it.spec = dict(id=pid)
            it.why = f'{pid} {pkg_name(pid)}：原片在 #{old}，那里的素材不合适，挪到这里——{why}'
            occupied.add(j); budget -= 1
            if pid.startswith('D'): dpos.add(j)

    def to_plan(self, a):
        slots = []
        zl = {}
        for j, s in enumerate(self.slots):
            cid, tin = self.assign[j]
            zoom = 1.0
            if s['role'] == 'zoom':
                k = j
                while k > 0 and self.slots[k - 1]['role'] == 'zoom': k -= 1
                zoom = ZOOM_CHAIN[min(j - k, 2)]
            slots.append(dict(i=s['i'], clip=cid, **{'in': round(tin, 3)}, crop=[0.5, 0.45], zoom=zoom, overlays=[], effects=[], why=''))
        tracks, transitions, log = [], {}, []
        plan = P.base_plan(a, slots)
        plan['template_effects'] = False
        hook = next((it for it in self.items if it.src == 'hook'), None)
        th = self.tpl.get('hook') or {}
        if hook:
            plan['hook']['type'] = hook.final or (hook.pid if hook.pid in RENDER_HOOKS else 'none')     # 片名类开场挑不到主体也照样出片名
            if hook.final == 'A6' and getattr(hook, 'prop', None):
                plan['hook'].update(hook.prop)
            if hook.final and hook.final != hook.pid:
                plan['hook'].update(t0=th.get('t0', 0), t1=th.get('t1', 0))
        # 模板里本来就有、代码里没需求表的 A/C/D（例如 C8、A4 这类不挑素材的）原样带上
        for j, s in enumerate(self.slots):
            for e in s.get('effects') or []:
                pid = e.get('id')
                if pid in REQ or pid == th.get('type'): continue
                self._emit(plan, slots, tracks, j, dict(e), pid)
        for it in self.items:
            st = 'kept' if it.final == it.pid else ('swapped' if it.final else 'dropped')
            log.append(dict(id=it.pid, src=it.src, slot=self.slots[it.pos]['i'], final=it.final, status=st, why=it.why,
                            pruned=getattr(it, 'pruned', None)))
            if it.src == 'hook': continue
            if it.src == 'trans':
                if not it.final:
                    fb = it.req.get('fallback')
                    sp = dict(id=fb[0] if fb else 'hard')
                    if fb and fb[1]: sp['frames'] = fb[1]
                    transitions[str(self.slots[it.pos]['i'])] = sp
                continue
            if not it.final or it.final.startswith('cue:'): continue
            e = dict(it.spec) if it.final == it.pid else dict(id=it.final)
            if it.ospec: e = dict(dict(it.ospec)[it.final], cue=it.spec.get('cue'))
            if it.carries_lyric() and it.final != it.pid:         # 歌词从叶面、卡片退到斑马线上印：字跟着带过去
                e.update(mode='lyric', **({'text': it.spec['text']} if it.spec.get('text') else {}))
            e.pop('cue', None)
            e.update(id=it.final, t0=it.t0, t1=it.t1)
            vk = VARIANT_KEY.get(it.final)
            v_ = self.final_variant(it, e)
            if vk and v_ and not e.get(vk) and not (it.final == it.pid and note_variant(it.final, it.spec)): e[vk] = v_
            self._emit(plan, slots, tracks, it.pos, e, it.final)
        for it in self.items:
            if it.why:
                p_ = it.pos
                slots[p_]['why'] += ('；' if slots[p_]['why'] else '') + it.why
            for p_, w in it.relwhy.items():
                if p_ != it.pos: slots[p_]['why'] += ('；' if slots[p_]['why'] else '') + w
        for j, sl in enumerate(slots):
            if not sl['why']:
                cl = self.clips[sl['clip']]
                wm, ww = want_match(self.slots[j].get('want') or '', cl)
                sl['why'] = (f'选镜提示「{self.slots[j]["want"]}」对上{ww}' if ww else '没有包装需求，按画面分和不重复挑') + f'（{cl.note.get("subject", "")}）'
            cl = self.clips[sl['clip']]
            _, lw = self.sem_score(j, cl, sl['in'], self.slots[j]['dur'])
            sg = cl.seg(sl['in'], sl['in'] + self.slots[j]['dur'])
            if sg: sl['why'] = f"画面：{sg['action']}" + (f"；{lw}" if lw else '') + '；' + sl['why']
            if j in self.short: sl['why'] = '⚠️ 素材不够，被迫重复取材（建议补拍或换镜头位少的模板）；' + sl['why']
            ts = self.slots[j].get('trans_in')
            if isinstance(ts, dict) and ts.get('id') == 'B23': sl['why'] = 'B23 首尾循环：复用开头镜头入点之前的画面（渲染时自动换），不算重复取材'
            if not sl['effects']: sl.pop('effects')
        plan['tracks'] = tracks
        plan['transitions'] = transitions
        log += missing_items(self.tpl)
        plan['orchestra'] = log
        self.add_focus(plan)
        self.place_lyrics(plan, log)
        return plan

    def place_lyrics(self, plan, log):
        """歌词不能丢：带歌词的包装在这段素材上哪种载体都挂不上（没有叶子卡片、没有斑马线），改成歌词字印在画面最干净的一块（天空、白墙、
        平整地面），写进计划的 text_cues；模板自带的歌词、吐槽（text_cues）也按这段素材挑位置：逐字散开的以主体为中心，其余放最干净的一块。"""
        cues = []
        for it in self.items:
            if it.src != 'effect' or it.final or not it.carries_lyric(): continue
            text = it.spec.get('text') or self.sung(it.t0, it.t1)
            if not text: continue
            cues.append(dict(slot=self.slots[it.pos]['i'], t0=round(it.t0, 3), t1=round(it.t1, 3), text=text, kind='lyric_small'))
            log.append(dict(slot=self.slots[it.pos]['i'], id=it.pid, final='歌词字', status='fallback',
                            why=f'{it.pid} {pkg_name(it.pid)} 这段素材上挂不上，歌词「{text}」改印在画面最干净的一块'))
        if cues: plan['text_cues'] = cues
        for c in list(self.tpl.get('text_cues') or []) + cues:
            j = next((k for k, s in enumerate(self.slots) if s['i'] == c['slot']), None)
            if j is None: continue
            sl = plan['slots'][j]
            f = sl.get('focus')
            if c['kind'] == 'lyric_scatter' and f:
                sl['text_at'] = [round((f[0] + f[2]) / 2, 3), round((f[1] + f[3]) / 2, 3)]
            else:
                sl['text_at'] = self.clean_spot(self.clips[sl['clip']], sl['in'] + c['t0'] - self.slots[j]['t0'], sl['in'] + c['t1'] - self.slots[j]['t0'])

    def sung(self, t0, t1):
        """t0-t1 正在唱的那句歌词（模板 lyrics 或 lyric_tags），没有返回空字符串。"""
        mid = (t0 + t1) / 2
        for a, b, line in self.tpl.get('lyrics') or []:
            if a - 0.15 <= mid < b + 0.15: return line
        return next((L['text'] for L in self.tags.get('lines') or [] if L['t0'] - 0.15 <= mid < L['t1'] + 0.15), '')

    def clean_spot(self, cl, a, b):
        """画面里最干净、能放一行字的地方（画面 0-1 坐标）：0.7 画宽 × 0.1 画高的横条在三帧里纹理最少，偏向画面中上，避开底部水印区。"""
        import cv2
        fr = self._frames(cl, max(0.0, a), max(a + 0.1, b))
        tex = np.mean([cv2.GaussianBlur(np.abs(cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.CV_32F)), (0, 0), 3)
                       for f in fr], axis=0)
        H_, W_ = tex.shape; bh, bw = int(0.1 * H_), int(0.7 * W_)
        best = None
        for y in np.arange(0.12, 0.72, 0.02):
            for x in (0.35, 0.5, 0.65):
                y0, x0 = int(y * H_ - bh / 2), int(x * W_ - bw / 2)
                v = float(tex[y0:y0 + bh, x0:x0 + bw].mean()) * (1 + 0.6 * abs(y - 0.38) + 0.2 * abs(x - 0.5))
                if best is None or v < best[0]: best = (v, [round(float(x), 3), round(float(y), 3)])
        return best[1]

    def add_focus(self, plan):
        """每个镜头位写 focus（主体框），渲染的运镜以它为中心放大、按它压幅度，主体不会被放大推出画面。"""
        import index_footage as ix
        want = {}
        for e in list(plan.get('tracks') or []) + [dict(x, slot_pos=j) for j, sl in enumerate(plan['slots']) for x in sl.get('effects') or []]:
            pid = e.get('id')
            if pid not in REQ or 0 not in REQ[pid]['rel']: continue
            j = e['slot_pos'] if 'slot_pos' in e else next((k for k, s in enumerate(self.slots) if s['t0'] - 1e-6 <= e.get('t0', -1) < s['t1'] - 1e-6), None)
            if j is None: continue
            want.setdefault(j, set()).update(l for t_ in REQ[pid]['rel'][0]['tiers'] for l in t_.get('labels') or [])
        for j, sl in enumerate(plan['slots']):
            cl = self.clips.get(sl['clip'])
            if not cl or not cl.idx: continue
            f = ix.focus_box(cl.idx, sl['in'], sl['in'] + self.slots[j]['dur'], want.get(j), sl.get('zoom', 1.0))
            if f: sl['focus'] = f
            else: sl.pop('focus', None)

    def _emit(self, plan, slots, tracks, pos, e, pid):
        import effects as fx
        import openers as op
        if pid in RENDER_HOOKS: return                  # 渲染器按模板 hook 自己画，编排只负责挑第一镜
        if pid in fx.REGISTRY:
            s = self.slots[pos]
            e = dict(e, t=round(max(0.0, e.get('t0', s['t0']) - s['t0']), 3))
            slots[pos].setdefault('effects', []).append(e)
        elif pid in op.REGISTRY:
            tracks.append(e)
        else:
            print(f'⚠️ 包装 {pid} 编排挂上了，但渲染登记表里没有它（第 {pos} 镜），没写进计划', flush=True)


# ======================================================================
# 素材库、索引
# ======================================================================
def find_lib(work, lib=None):
    if lib: return lib
    if os.path.exists(os.path.join(work, 'footage.json')) and (os.path.isdir(os.path.join(work, 'index')) or
                                                            not os.path.exists(os.path.join(os.path.dirname(os.path.abspath(work)), 'footage.json'))):
        return work
    up = os.path.dirname(os.path.abspath(work))
    if os.path.exists(os.path.join(up, 'footage.json')): return up
    return work


def load_index(lib):
    """优先用 index_footage.load_index；没有这个模块时直接读 <素材库>/index/*.json。"""
    try:
        sys.path.insert(0, HERE)
        import index_footage
        if hasattr(index_footage, 'load_index'): return index_footage.load_index(lib)
    except ImportError:
        pass
    out = {}
    for p in glob.glob(os.path.join(lib, 'index', '*.json')):
        try:
            j = load_json(p)
            if isinstance(j, dict) and j.get('clip'): out[j['clip']] = j
        except Exception: pass
    return out


def ensure_index(lib, foot):
    idx = load_index(lib)
    miss = [c['id'] for c in foot['clips'] if c['id'] not in idx]
    if miss and os.path.exists(os.path.join(HERE, 'index_footage.py')):
        print(f'素材索引缺 {len(miss)} 段，先建索引……', flush=True)
        r = subprocess.run([sys.executable, os.path.join(HERE, 'index_footage.py'), lib, '--only', ','.join(miss)])
        if r.returncode == 0: idx = load_index(lib)
    return idx


def music_energy(tid, slots):
    """每个镜头位这段音乐的能量 0-3（代码算：响度 RMS 按整首歌的分位数分四档；有歌词意境标注的再和这句的演唱能量平均）。"""
    p = song_path(tid, 'music.m4a')
    if not os.path.exists(p): return {}
    try:
        import librosa
        y, sr = librosa.load(p, sr=22050, mono=True)
        rms = librosa.feature.rms(y=y, hop_length=2205)[0]          # 10 Hz
    except Exception as e:
        print(f'音乐能量算不了，跳过：{e}', flush=True); return {}
    qs = np.quantile(rms, [0.25, 0.5, 0.75])
    out = {}
    for j, s in enumerate(slots):
        seg = rms[int(s['t0'] * 10):max(int(s['t0'] * 10) + 1, int(s['t1'] * 10))]
        v = float(seg.mean()) if len(seg) else float(rms.mean())
        out[j] = float(np.searchsorted(qs, v))
    return out


def load_tags(tid):
    p = song_path(tid, 'lyric_tags.json')
    return load_json(p) if os.path.exists(p) else {}


def write_table(orc, plan, path):
    """编排表：每个镜头位唱哪句 → 用哪个场景哪一秒 → 画面 → 挂什么 → 为什么。"""
    rows = ['| 镜头位 | 时间 | 歌词 | 素材@入点（场景） | 画面 | 包装 | 理由 |', '|---|---|---|---|---|---|---|']
    byslot = {}
    for L in plan['orchestra']:
        if L['final']: byslot.setdefault(L['slot'], []).append(L['final'])
    for sl, ts, line in zip(plan['slots'], orc.slots, orc.lines):
        cl = orc.clips[sl['clip']]
        sg = cl.seg(sl['in'], sl['in'] + ts['dur']) or {}
        pk = [x for x in byslot.get(sl['i'], []) if not str(x).startswith('cue:')]
        why = sl['why'].replace('|', '/')
        rows.append(f"| #{sl['i']} | {ts['t0']:.1f}-{ts['t1']:.1f} | {line['text'] if line else ''} | {sl['clip']}@{sl['in']:.1f}（{orc.group.get(sl['clip'])}） | "
                    f"{sg.get('action', cl.note.get('subject', ''))} | {' '.join(pk)} | {why} |")
    open(path, 'w').write('\n'.join(rows) + '\n')


def refine_kick(orc, a_work):
    """--fine：A6 第 1 镜再用 find_kick_window 精跟起飞时刻，结果和索引给的入点差得远时以精跟为准。"""
    hook = next((it for it in orc.items if it.src == 'hook'), None)
    if not hook or hook.final != 'A6': return
    from openers.wild import find_kick_window
    pos = hook.pos; s = orc.slots[pos]
    cid, tin = orc.assign[pos]
    c = orc.clips[cid].c
    res = find_kick_window(c, s['dur'], motion=s.get('motion'), top=1, max_tries=2)
    if res:
        r = res[0]
        print(f'精跟：{cid} 起飞 {r["t_launch"]:.2f}s → 入点 {r["in"]:.2f}（索引给 {tin:.2f}）', flush=True)
        orc.assign[pos] = (cid, round(r['in'], 3))
        hook.why += f'；精跟起飞 {r["t_launch"]:.2f}s'


def main():
    ap = argparse.ArgumentParser()
    P.add_args(ap)
    ap.add_argument('--lib', default=None, help='素材库目录（footage.json、footage_notes.json、index/ 所在），默认工作目录或它的上一级')
    ap.add_argument('--fine', action='store_true', help='A6 开场再精跟一次起飞时刻（慢）')
    ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--no-build', action='store_true', help='缺索引也不自动建（另一个进程正在建时用）')
    ap.add_argument('--refocus', action='store_true', help='不重新编排，只给已有的 edit_plan.json 补写每个镜头位的主体框 focus（手改过的计划也能用）')
    ap.add_argument('--usage', default=None, help='批量剪多条片子时的用量记录（json），让每条优先用别的片子用得少的场景和素材；剪完把本条用到的场景和素材加进去')
    ap.add_argument('--keep-exposure', action='store_true', help='素材拍摄时已经压过曝光，渲染不再整片压曝光')
    a = ap.parse_args()
    tpl = load_template(a.template)
    lib = find_lib(a.work, a.lib)
    os.makedirs(a.work, exist_ok=True)
    for f in ('footage.json', 'footage_notes.json'):
        src, dst = os.path.join(lib, f), os.path.join(a.work, f)
        if os.path.abspath(src) != os.path.abspath(dst) and os.path.exists(src) and not os.path.exists(dst): shutil.copy(src, dst)
    foot = load_json(os.path.join(lib, 'footage.json'))
    notes_p = os.path.join(lib, 'footage_notes.json')
    notes = load_json(notes_p) if os.path.exists(notes_p) else {}
    idx = load_index(lib) if a.no_build else ensure_index(lib, foot)
    out = os.path.join(a.work, 'edit_plan.json')
    if not idx:
        print('⚠️ 没有素材索引（识别环境不可用或建索引失败），退回 plan.py 老派片', flush=True)
        save_json(P.base_plan(a, P.assign_slots(tpl, foot)), out); return
    import scene_group, profile_footage
    scenes = scene_group.load_scenes(lib)
    profile = profile_footage.load_profile(lib)
    if not profile: print('⚠️ 没有素材档案（footage_profile.json），包装只按识别挂、不看歌词意境', flush=True)
    tags = load_tags(a.template)
    energy = music_energy(a.template, tpl['slots'])
    if tags:
        for j, s in enumerate(tpl['slots']):
            mid = (s['t0'] + s['t1']) / 2
            L = next((L for L in tags.get('lines') or [] if L['t0'] - 0.15 <= mid < L['t1'] + 0.15), None)
            if L is not None and j in energy: energy[j] = (energy[j] + L.get('energy', energy[j])) / 2
    usage = load_json(a.usage) if a.usage and os.path.exists(a.usage) else {}
    orc = Orchestra(tpl, foot, notes, idx, a.quiet, profile=profile, scenes=scenes, tags=tags, energy=energy, usage=usage)
    if a.refocus:
        plan = load_json(out)
        orc.add_focus(plan)
        save_json(plan, out)
        print(f"补写主体框：{sum(1 for s in plan['slots'] if s.get('focus'))}/{len(plan['slots'])} 个镜头位 → {out}")
        return
    orc.run()
    if a.fine: refine_kick(orc, a.work)
    plan = orc.to_plan(a)
    if not plan.get('city'):                 # 开场城市名：没给 --city 就取开场那镜素材的拍摄城市（素材库 places.json，按 GPS 对照），没有就不写城市名
        pl = load_json(os.path.join(lib, 'places.json')).get('places', {}) if os.path.exists(os.path.join(lib, 'places.json')) else {}
        plan['city'] = pl.get(plan['slots'][0]['clip']) if plan['slots'] else None
    if a.keep_exposure: plan['exposure_ev'] = 0.0
    save_json(plan, out)
    write_table(orc, plan, os.path.join(a.work, 'orch_table.md'))
    if a.usage:
        for sc_ in {orc.group.get(sl['clip'], sl['clip']) for sl in plan['slots']} | {'clip:' + sl['clip'] for sl in plan['slots']}:
            usage[sc_] = usage.get(sc_, 0) + 1
        save_json(usage, a.usage)
    # ---------- 终端报告 ----------
    print(f"模板 {tpl['name']}（{a.template}）：{len(plan['slots'])} 个镜头位，用了 {len({s['clip'] for s in plan['slots']})}/{len(foot['clips'])} 段素材，索引 {len(idx)} 段")
    byslot = {}
    for L in plan['orchestra']: byslot.setdefault(L['slot'], []).append(L)
    for sl, ts in zip(plan['slots'], orc.slots):
        tags = []
        for L in byslot.get(sl['i'], []):
            mark = {'kept': '', 'swapped': '→' + str(L['final']), 'dropped': '✗', 'missing': '✗未实现', 'fallback': '→歌词字'}[L['status']]
            tags.append(f"{L['id']}{mark}")
        cl = orc.clips[sl['clip']]
        print(f"  #{sl['i']:<2} {ts['role']:<6} {('挂 ' + ' '.join(tags)) if tags else '—':<22} {sl['clip']}@{sl['in']:.2f}s  {sl['why']}")
    for v in orc.vlog: print('  复核：' + v)
    st = [L['status'] for L in plan['orchestra']]
    pr = [L.get('pruned') for L in plan['orchestra'] if L.get('pruned')]
    n_now = len(plan['tracks']) + sum(len(s.get('effects') or []) for s in plan['slots']) + (1 if plan['hook'].get('type') not in (None, 'none') and plan['hook'].get('type') in __import__('openers').REGISTRY else 0)
    print(f"原片包装数 {orc.orig_n} → 编排后 {n_now}；砍掉：播不完 {pr.count('播不完')}、过密 {pr.count('过密')}")
    print(f"包装：挂上 {st.count('kept')}，换成同类 {st.count('swapped')}，放弃 {st.count('dropped')}，代码没实现 {st.count('missing')} → {out}")


if __name__ == '__main__':
    main()

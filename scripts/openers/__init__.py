"""开场库：每个开场是一条跨镜头的动画轨道，一个模板一个文件（base.py 是公共部分和轨道基类的说明）。"""
from .base import Track, song_parts
from .suzhou import StickerTitle, NowPlayingWidget
from .sweet import BrushLyrics
from .autumn import OrangeHit, ScreenRain
from .wild import EmojiKick
from .moment import PhoneUIBurst
from .fuji import WechatCards, ProductFly, SongPoster, RetroWindow
from .collage import CollagePoster

REGISTRY = {'A3': StickerTitle, 'A4': BrushLyrics, 'A5': OrangeHit, 'A6': EmojiKick, 'A7': PhoneUIBurst, 'A8': WechatCards, 'A8b': ProductFly,
            'A9': SongPoster, 'A10': RetroWindow, 'A11': NowPlayingWidget, 'A13': CollagePoster, 'D7': ScreenRain}
NAMES = {'A3': '贴纸字标题', 'A4': '毛笔歌词落地', 'A5': '橘子砸中主体', 'A6': 'emoji 踢飞', 'A7': '手机通知炸场', 'A8': '3D 微信卡', 'A8b': '产品飞入悬浮',
         'A9': '歌曲海报', 'A10': '复古窗口', 'A11': '正在播放小组件', 'A13': '拼贴海报开场', 'D7': '屏幕橘子雨'}


import decor as _decor                     # 物体配包装（D 类）和开场共用同一套轨道接口


def collect(tpl, plan):
    """这条片子要跑的开场/大包装轨道：hook（模板或计划指定，类型在 REGISTRY 里）+ 模板镜头位 effects 里的 A 类 + 计划 tracks。"""
    out = []
    hook = dict(tpl.get('hook') or {}, **(plan.get('hook') or {}))
    if hook.get('type') in REGISTRY: out.append(dict(hook, id=hook['type']))
    if plan.get('template_effects', True):
        for s in tpl['slots']:
            for e in s.get('effects') or []:
                if e.get('id') in REGISTRY and e.get('id') != hook.get('type'):
                    out.append(dict(e, t0=e.get('t0', s['t0']), t1=e.get('t1', s['t1'])))
    for e in plan.get('tracks') or []:
        if e.get('id') in REGISTRY: out.append(e)
    return out

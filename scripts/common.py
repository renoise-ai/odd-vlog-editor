"""odd-vlog 公共工具：探测素材、HDR 转 SDR、路径与时间换算。"""
import json, os, subprocess, tempfile

SKILL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATES = os.path.join(SKILL, 'templates')
ASSETS = os.path.join(SKILL, 'assets')
VIDEO_EXT = ('.mp4', '.mov', '.m4v', '.MP4', '.MOV', '.M4V')
W, H, FPS = 1080, 1440, 30

FONT_DIRS = [os.path.join(ASSETS, 'fonts')] + [d for d in os.environ.get('ODD_FONT_DIRS', '').split(':') if d] + ([] if os.environ.get('ODD_FONT_ONLY') else [
    '/System/Library/Fonts', '/System/Library/Fonts/Supplemental', '/Library/Fonts', os.path.expanduser('~/Library/Fonts'),
    '/System/Library/AssetsV2',                                   # macOS 按需下载的中文字体
    '/usr/share/fonts', '/usr/local/share/fonts', os.path.expanduser('~/.fonts'), os.path.expanduser('~/.local/share/fonts')])
_font_index = None


def find_font(*names):
    """在 Mac 和 Linux 的字体目录里找字体。names 可以是文件名或通配符（不区分大小写），按顺序取第一个找到的。"""
    import fnmatch
    global _font_index
    if _font_index is None:
        _font_index = []
        for d in FONT_DIRS:
            for root, _, files in os.walk(d):
                _font_index += [(f.lower(), os.path.join(root, f)) for f in files if f.lower().endswith(('.ttf', '.ttc', '.otf'))]
    for n in names:
        n = n.lower()
        hit = sorted(p for f, p in _font_index if fnmatch.fnmatch(f, n))
        if hit: return hit[0]
    raise FileNotFoundError(f'找不到字体：{names}')


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def probe(path):
    """返回时长、显示宽高（已按旋转校正）、帧率、是否 HDR、是否有音轨。"""
    r = run(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', path])
    j = json.loads(r.stdout)
    v = next(s for s in j['streams'] if s['codec_type'] == 'video')
    w, h = int(v['width']), int(v['height'])
    rot = 0
    for sd in v.get('side_data_list', []) or []:
        if 'rotation' in sd: rot = int(sd['rotation'])
    if 'rotate' in v.get('tags', {}): rot = int(v['tags']['rotate'])
    if abs(rot) % 180 == 90: w, h = h, w
    num, den = (v.get('avg_frame_rate') or v.get('r_frame_rate') or '30/1').split('/')
    fps = float(num) / float(den) if float(den) else 30.0
    trc = v.get('color_transfer', '')
    return dict(duration=float(j['format'].get('duration') or v.get('duration') or 0), width=w, height=h, fps=round(fps, 3),
                hdr=trc in ('arib-std-b67', 'smpte2084'), has_audio=any(s['codec_type'] == 'audio' for s in j['streams']))


_has_zscale = None


def sdr_chain(hdr):
    """HDR（iPhone HLG / 杜比视界）素材先色调映射到 SDR，否则画面发灰发白。
    ffmpeg 没编进 zscale 时（部分 Linux 版本）退回 colorspace 滤镜，色彩略差但不会发灰。"""
    global _has_zscale
    if not hdr: return 'format=yuv420p'
    if _has_zscale is None:
        f = subprocess.run(['ffmpeg', '-hide_banner', '-filters'], capture_output=True, text=True).stdout
        _has_zscale = ' zscale ' in f and ' tonemap ' in f
    if _has_zscale:
        return ('zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0,'
                'zscale=t=bt709:m=bt709:r=tv,format=yuv420p')
    return 'colorspace=all=bt709:iall=bt2020:fast=1,eq=contrast=1.08:saturation=1.1,format=yuv420p'


def song_path(tid, filename):
    """Prefer the removable song pack. Keep existing in-template libraries readable."""
    p = os.path.join(SKILL, 'songs', tid, filename)
    legacy = os.path.join(TEMPLATES, tid, filename)
    return legacy if not os.path.isfile(p) and os.path.isfile(legacy) else p


def template_music(tid):
    """Use local audio or trim the same passage from the template's source URL."""
    p = song_path(tid, 'music.m4a')
    if os.path.exists(p): return p
    t = load_template(tid)
    src = t.get('music_source')
    hint = f"Place your own copy of the song at {os.path.relpath(p, SKILL)} (relative to the skill folder)."
    if not src or not src.get('url'):
        raise SystemExit(f"No music_source URL for {tid}. {hint}")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(p)) as tmp:
        raw, trimmed = os.path.join(tmp, 'source'), os.path.join(tmp, 'trim.m4a')
        try:
            _fetch_music(t, raw, trimmed, '-fsSL')
            os.replace(trimmed, p)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise SystemExit(f"Could not fetch or trim audio for {tid}. {hint}") from exc
    return p


def _fetch_music(t, raw, dest, curl_flags):
    src = t['music_source']
    subprocess.run(['curl', curl_flags, '--max-time', '120', '-o', raw, src['url']], check=True)
    off = src.get('offset', 0)
    # offset 为负：音乐文件比视频晚开始（抖音音乐比视频短一点），前面补静音
    pre = ['-af', f'adelay={int(-off * 1000)}:all=1,apad'] if off < 0 else []
    subprocess.run(['ffmpeg', '-v', 'error', '-y'] + (['-ss', f'{off:.3f}'] if off > 0 else []) + ['-i', raw] + pre +
                   ['-t', f"{t['duration']:.3f}", '-c:a', 'aac', '-b:a', '256k', dest], check=True)


def load_json(p): return json.load(open(p, encoding='utf-8'))


def save_json(obj, p):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    json.dump(obj, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


def load_template(tid):
    p = os.path.join(TEMPLATES, tid, 'template.json')
    if not os.path.exists(p):
        raise SystemExit(f'没有模板 {tid}，可选：{", ".join(sorted(os.listdir(TEMPLATES)))}')
    tpl = load_json(p)
    if not tpl.get('song_pack'):
        return tpl
    path = song_path(tid, 'lyrics.json')
    pack = load_json(path) if os.path.isfile(path) else {}
    for key in ('lyrics', 'lyrics_display'):
        if key in pack: tpl[key] = pack[key]
    if pack.get('text_cues'):
        tpl.setdefault('text_cues', []).extend(pack['text_cues'])
    if tpl.get('hook', {}).get('type') == 'A4' and not tpl.get('lyrics'):
        tpl['hook']['type'] = 'none'
    for slot in tpl['slots']:
        for effect in list(slot.get('effects') or []):
            key = effect.pop('song_key', None)
            if key:
                effect.update(pack.get('effects', {}).get(key, {}))
            if effect.pop('needs_lyrics', False) and not (tpl.get('lyrics') or effect.get('text')):
                slot['effects'].remove(effect)
    return tpl


# 拼图、预览图上的标签字体（Mac / Linux 都能找到）
LABEL_FONTS = ('Arial.ttf', 'Helvetica.ttc', 'DejaVuSans.ttf', 'LiberationSans-Regular.ttf', 'NotoSans-Regular.ttf', '*Sans*.ttf')
CJK_FONTS = ('PingFang.ttc', 'STHeiti Medium.ttc', 'NotoSansCJK*', 'NotoSansSC*', 'SourceHanSans*', 'wqy-microhei.ttc')


def save_sheet(img, path):
    """存拼图。设了 ODD_SHEET_KB就压到这个大小以内。"""
    import io
    lim = int(os.environ.get('ODD_SHEET_KB', '0')) * 1024
    img = img.convert('RGB')
    if not lim:
        img.save(path, quality=80); return path
    q, im = 75, img
    while True:
        buf = io.BytesIO(); im.save(buf, 'JPEG', quality=q)
        if buf.tell() <= lim or (q <= 40 and im.width < 500): break
        if q > 50: q -= 10
        else: im = im.resize((int(im.width * 0.85), int(im.height * 0.85)))
    open(path, 'wb').write(buf.getvalue())
    return path

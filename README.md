<div align="center">

# ODD 卡点 Vlog 剪辑 Skill · odd-vlog-editor

**把一趟旅行随手拍的几十段视频交给 Claude Code、Codex、Antigravity 或 Grok。选一首歌，Agent 会把开罐、回头、起跳这些小动作剪在鼓点上，给主体贴上会动的手绘符号，导出一条竖屏 MP4。**

[开箱即用](#开箱即用) · [能做什么](#能做什么) · [12 个模板](#12-个模板) · [手法库](#手法库) · [安装](#安装) · [快速开始](#快速开始) · [Renoise](#搭配-renoise) · [常见问题](#常见问题) · [English](README.en.md)

</div>

| 12 | 14 | 32 | 14 |
|:---:|:---:|:---:|:---:|
| 个卡点模板 | 种开场 | 种转场和主体特效 | 种物体装饰 |

本地剪辑和渲染无需 Renoise 账号。成片示例即将上线。

## 开箱即用

<div align="center">

不想自己装环境？到 [Renoise](https://renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-zh-top-text) 上传旅行素材，让 Agent 帮你剪片，也可以生成一个超现实开场。

[Renoise 网页版](https://renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-zh-top-web)
[Renoise 桌面版下载](https://renoise.ai/download?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-zh-top-desktop)
[Renoise 手机 App](https://renoise.onelink.me/Gxyb?pid=github&c=official-aini-odd-vlog-editor&af_sub1=readme-zh-top-app&af_web_dp=https%3A%2F%2Frenoise.ai%2F%3Futm_medium%3Dgithub%26utm_source%3Dofficial-aini-odd-vlog-editor%26utm_content%3Dreadme-zh-top-app)
[Renoise 企业版](https://enterprise.renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-zh-top-enterprise)

**🔥 Renoise 限时活动**

| Advanced 年付首年 ¥3,363 | Cutting Room 云端自动剪辑 | 顶尖视频模型每秒价格 |
|:---:|:---:|:---:|
| 2.1 折，每天不到 ¥10 | Advanced 会员限时免费 | 全网最低价 |
| [去订阅 →](https://renoise.ai/pricing?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-zh-top-promo-annual) | [去剪片 →](https://renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-zh-top-promo-cutting-room) | [看比价 →](https://compare.renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-zh-top-promo-compare) |

<sub>Cutting Room 剪成片不扣积分，剪辑中生成新画面照常扣积分。比价覆盖 HappyWan、Seedance 2.5、Seedance 2.0、MAGI-2。</sub>

[完整比价看 compare.renoise.ai →](https://compare.renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-zh-top-compare-site)

</div>

## 能做什么

- **挑镜头**　找出每段素材里清楚、稳定、有动作的几秒。比如一只猫先歪头再跑开，剪辑点就可以放在它起跑的瞬间。同一地点、同一时段拍的几个近似镜头尽量只用一次。
- **跟音乐剪**　套用模板的拍点、推拉和硬切。歌词唱到某个物件时优先找它，副歌多用动作大的画面。
- **让字和贴纸跟着画面走**　片名可以被路过的人挡住，问号跟着猫头转，歌词沿着斑马线铺开。找不到合适的物体就跳过。
- **检查成片**　先看编排表，再看带坐标的预览和逐镜检查图。可选满屏 3:4 或黑底 9:16 卡片。最后只交付 MP4。

## 12 个模板

| 模板 ID | 画幅 | 时长 | BGM | 开场和包装 |
|---|---|---:|---|---|
| `note-flash` | 3:4 | 18.4 s | 抖音原声 | 黄色立体片名，便签固定，背景半拍一换 |
| `city-collage` | 3:4 | 16.1 s | 抖音原声 | 撕纸拼贴和两行片名，中段三连推近 |
| `city-ring` | 3:4 | 14.5 s | 《花田错》（王睿卓版主歌） | 城市名和环绕署名，圆角黑框 |
| `summer-pov` | 3:4 | 16.5 s | 抖音原声 | 粉笔星星从手边炸开，结尾三连闪 |
| `beat-relay` | 3:4 | 18.1 s | 抖音原声 | 立体片名跟随主体，手绘光环和问号接力 |
| `winter-player` | 3:4 | 16.3 s | 《雨爱》（DinDin 版） | 播放条开场，歌词贴在屏幕、手边和叶面 |
| `brush-drop` | 9:16 卡片 | 22.9 s | 《梦醒时分》（翻唱） | 毛笔字落地回弹，杯瓶拟人，老电视关机 |
| `river-title` | 3:4 | 22.9 s | 《苏州河》（薛凯琪） | 贴纸字藏在树后，人物先于背景入场 |
| `orange-loop` | 9:16 卡片 | 19.7 s | 《手写的从前》（周杰伦） | 橘子弹起砸中下一镜主体，首尾循环 |
| `phone-burst` | 9:16 卡片 | 24.5 s | 抖音原声 | 五张手机界面从巷子深处飞出，九宫格翻牌 |
| `fuji-poster` | 3:4 | 16.6 s | 《富士山下》（陈奕迅） | 立体微信通知、歌曲海报和复古窗口 |
| `emoji-kick` | 9:16 卡片 | 22.3 s | 抖音原声 | 表情飞到下一镜路牌上，末六镜逐拍切 |

每套模板的开场、转场、画幅都能换，卡点时间轴保持不变。

## 手法库

- **开场 A 系列**　14 种，包括便签快闪、通知卡、拼贴海报和毛笔字。
- **26 种转场和 6 种镜头内特效**　24 种 B 转场（含 B19g 金色粒子、B23 循环），另有 8 种 C 手法，比如主体闪白、全息分身、碎裂掉落。
- **物体装饰 D 系列**　14 种。比如给杯子画表情、给车窗贴眼睛、让路灯边的藤蔓开花。

[全部手法和选镜条件](references/techniques.md) · [拍摄建议](references/style.md)

## 安装

Agent 需要能读 `SKILL.md`、看图片、运行本地命令。建议用 Python 3.12。下面以 Claude Code 为例，其他 Agent 换成对应的技能目录，例如 Codex 的 `~/.codex/skills/odd-vlog-editor`。

```bash
git clone https://github.com/renoise-ai/odd-vlog-editor.git ~/.claude/skills/odd-vlog-editor
cd ~/.claude/skills/odd-vlog-editor
# macOS
brew install ffmpeg
# Debian / Ubuntu 可改用 sudo apt install ffmpeg git curl python3-venv fonts-noto-cjk fonts-noto-color-emoji
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash scripts/setup_vision.sh
```

macOS 装好 Xcode 命令行工具后用系统 Vision，安装脚本会从 Swift 源码编译。Linux 用 MediaPipe 和 rembg。进阶识别会另建环境，首次下载约 1.5 GB 模型，负责找物体、跟踪轮廓、判断前后遮挡。缺少识别环境时会简化部分转场。以后开新终端先在技能目录激活 `.venv`。

## 快速开始

把原片放进同一个文件夹，试试这样告诉 Agent。

> 用 odd-vlog-editor 把 ~/Videos/trip 里的手机视频剪成一条卡点 vlog。先看素材，推荐一个模板，署名写我的名字。先给我看编排表，开场不用 AI。

确认选镜后可以直接说“把第 5 镜换成猫回头的那一段”。预览通过后，成片在 `~/Videos/trip/_odd/out/`。建议准备至少 15 段，每段 3–4 秒。

## 搭配 Renoise

想让一轮满月从街角的楼后面升起来？选一段天空干净、机位稳定的街景，用 [Renoise](https://renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-zh-renoise) 在原镜头上添加月亮。只改开头一镜，后面沿用实拍。详见 [AI 开场指南](references/ai_hook.md)。

限时活动以 [Renoise 订阅页](https://renoise.ai/pricing?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-zh-renoise-promo-terms) 为准。

- **Advanced 年付首年 ¥3,363**，原价 ¥16,016，2.1 折，每天不到 ¥10。[去订阅](https://renoise.ai/pricing?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-zh-renoise-promo-annual)
- **Cutting Room 云端自动剪辑，Advanced 会员限时免费**，素材传上去，云端 Agent 剪成带字幕、动效、卡点配乐的成片，按你的意见接着改。
- **顶尖视频模型每秒价格全网最低**，HappyWan、Seedance 2.5、Seedance 2.0、MAGI-2 的逐档比价见 [compare.renoise.ai](https://compare.renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-zh-renoise-promo-compare)。

公司或团队批量用，可以找 [Renoise 企业版](https://enterprise.renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-zh-renoise-enterprise)，享受企业采购优惠、专属 GPU 算力、不用客户数据训练模型、连接 Figma 和 Canva、专属对接人，在页面上留下联系方式，我们会联系你。

在 Renoise 里生成要花积分，Agent 每次生成前会先报价，你确认了才扣。

| 网页版 | 桌面版 | 手机 App | 企业版 |
|:---:|:---:|:---:|:---:|
| [renoise.ai](https://renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-zh-renoise-web) | [Mac 下载](https://renoise.ai/download?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-zh-renoise-desktop) | [iPhone · Android](https://renoise.onelink.me/Gxyb?pid=github&c=official-aini-odd-vlog-editor&af_sub1=readme-zh-renoise-app&af_web_dp=https%3A%2F%2Frenoise.ai%2F%3Futm_medium%3Dgithub%26utm_source%3Dofficial-aini-odd-vlog-editor%26utm_content%3Dreadme-zh-renoise-app) | [联系我们](https://enterprise.renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-zh-renoise-enterprise-table) |

## 常见问题

**需要先剪好素材吗？**  
直接给原片即可。横拍也能用，Agent 会检查裁成 3:4 后主体有没有被切掉。

**能只保留代码和模板吗？**  
可以去掉整个 `songs/`。渲染时，有 `music_source` 的模板会尝试下载并截取配乐。链接失效或没有链接时，把自己有权使用、与模板时间轴对齐的音频放到 `songs/<模板 ID>/music.m4a`。没有歌词就跳过歌词效果。

**想换歌怎么办？**  
切点跟原配乐绑定。换成其他节奏的歌，需要重新对齐时间轴。

**本地剪辑要花积分吗？**  
不用。选择 Renoise 生成开场时，Agent 会先报价，等你在对话里明确同意后才生成。

## 许可证

代码和用代码绘制的素材采用 [MIT](LICENSE) 许可证。字体、模型和其他依赖见[第三方声明](THIRD_PARTY_NOTICES.md)。

**`songs/` 中的歌曲和歌词归各自权利人所有，仅供个人、非商业模板使用，不在 MIT 许可范围内。权利人提出要求后，我们会移除相应内容。**

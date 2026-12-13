# Footage profiles for frame reviewers

The orchestrator uses your observations to select clips, graphics and matching lyrics. Avoid arbitrary pairings such as a question mark over someone at a convex mirror or a face covering handwriting on a mug. Back every field with visible evidence. Leave weak fits out.

## Input

- `sheets/<clip-id>_<page>.jpg` samples every 0.5 s. Read seconds at top left. Yellow outlines show the default 3:4 crop. You can use an object outside that crop if you describe the required left, right or upward shift in `why`.
- `sheets/<clip-id>.txt` reports duration, object visibility ratios, events (hit, accelerate or launch, stop, contact) and subject states. Detection can mistake a corgi for a cow or pick up a distant car. Trust the images, using event times for precision.
- The parent folder's `footage_notes.json` contains existing one-line descriptions.

## Output

Write one `<clip-id>.json` here in `profile/`. Follow the schema at the top of `scripts/profile_footage.py` in the skill. From the skill root run `python3 scripts/profile_footage.py check <work>` and correct every error.

### Segments

Split every 2 s. Merge adjacent unchanged spans up to 6 s. Always split where the picture changes. The validator expects the Chinese values below verbatim.

- subject — 人 / 多人 / 情侣 / 人群 / 狗 / 猫 / 其他动物 / 物体 / 食物饮品 / 车船飞机 / 建筑 / 风景
- shot — 特写 / 近景 / 中景 / 远景 / 第一人称 / 俯拍 / 航拍
- light — 日出 / 白天 / 黄昏 / 夜晚 / 室内
- place — 海边 / 沙滩 / 湖边 / 河边 / 山 / 雪山 / 街道 / 城市地标 / 公园草地 / 乡野 / 家里 / 店里 / 美术馆 / 球场 / 交通工具里 / 空中 / 其他
- mood (1–2) — 温柔 / 欢快 / 热闹 / 安静 / 孤独 / 怀旧 / 浪漫 / 搞怪 / 壮阔
- imagery (0–6 visible motifs) — 雨 雪 冷 海 水 风 日落 夕阳 月亮 夜景 灯光 烟花 花 树 叶子 草地 山 雪山 天空 云 阳光 街道 路 车 火车 船 飞机 桥 城市 人群 情侣 朋友 家人 宠物 动物 奔跑 走路 跳舞 拥抱 牵手 挥手 回头 笑 鬼脸 喝东西 吃东西 音乐 演出 等待 告别 远方 旅行 窗 镜子 背影 独处 冬天 秋天 夏天 春天 雕塑 艺术 甜 玩耍 打闹 自由 思念
- energy — 0 nearly still / 1 slow / 2 clear movement / 3 intense action or impact (punch, kick, rush toward camera)
- quality — 0 unusable (blur, black, blocked) / 1 barely usable / 2 normal / 3 striking composition and light, suitable for the first or last shot
- action — one plain sentence about these 2 seconds, e.g. “The second punch hits the question block and its surface wobbles.”

### Fits

Only record scores 1–3. Give 3 for the exact motivation (real impact, kick or phone screen), 2 for a plausible substitute, and 1 for a stretch the orchestrator will rarely use. **Score low when uncertain.**

For each entry give `pkg`, `score`, `t0` and `t1` in clip seconds, optional `at` for the key instant such as impact, `target` using an English detection term (person, face, dog, cup, bottle, car, tree, street lamp, street sign, mirror, poster, ground…), a one-sentence `why` and optional `avoid`. Use only these package IDs.

| ID | Graphic | Strong match (3) | Exclude or downgrade |
|---|---|---|---|
| A3 | Three sticker letters drop and rebound between layers | Foreground trunk, post or person and clear sky or wall behind | Clutter, no space |
| A4 | Brush letters fall onto the ground | Steady frame with ground or tabletop below | Shake, no landing surface |
| A5 | Shot 1, orange launches off ground | Downward view with person or animal passing as if kicking | No ground |
| A5hit | Shot 2, falling orange triggers red hit and anger | Animal or person ducks, freezes, turns or stares blankly | Tiny or exiting subject |
| A6 | Emoji covers a small object and flies with it | Ball or bottle actually kicked or nudged away by a dog, at = launch | Static object |
| A6sign | Emoji lands on and covers the next sign | Clear road or shop sign | — |
| A7 | Phone notifications fly along a street | Street with depth and people | Indoor close-up |
| A8 | 3D WeChat notification | Holding or looking at a phone, or waiting quietly for news | — |
| A8b | Floating product | Whole cup, bottle, toy or flower in view | Half cropped |
| A9 | Song poster breakout | Distinct car, person or animal approaching camera | Tiny subject |
| A10 | Retro Windows frame | Steady, centered composition | — |
| A11 | Now Playing widget pops from a waving hand | Raised or waving hand, leaf, flower or card in hand | — |
| B12 | Next subject fades in before background | Clear, separate person, animal or object, at = best pose | Blurred, occluded or tiny |
| B13 | Hold foreground and replace background | Large, distinct subject or handheld item | — |
| B14 | Previous subject lingers then disappears | Clear subject still visible at the end | Already exiting |
| B15 | Cutout flies into a similar object | Clear cup, ball or hat | — |
| B16 | Freeze with torn white edges | Clear subject, poster or frame | — |
| B21 | Push into a flat surface and flip | Artwork, poster or magazine filling part of frame | — |
| C1 | Red hit flash | Person or animal hit, bumped, startled or stopping abruptly, at = event | Calm walking |
| C2 | Two white flashes on drums | Distinct subject | — |
| C3 | Two holographic copies split and merge | One centered person standing or acting against a simple background | Group or small person |
| C5 | Nine copies charge forward | Running toward camera or pushing a cup into lens | Moving away, back turned |
| C6 | Shatter, tear and fall | Object struck, e.g. question block, at = impact, or whole sign, poster or sculpture | Never shatter people, animals or scenery |
| C7 | Color-cycling silhouette sinks | Strong silhouette or sculpture | — |
| C8 | Slow in-shot roll | Steady, symmetrical or sky-heavy frame | — |
| D1 | Cup or bottle face, arms and name tag | Clear whole container with blank space. Choose kawaii for stationary, cry being handed over, xd held, wow fallen and rolling, angry or duo side by side, rim being filled, burst ice-cream cone | Tiny cup or printed, handwritten or patterned surface. Lower score and add to avoid |
| D2 | Windshield cartoon eyes | Front-facing train, bus or car with large windshield | Distant or side view |
| D3 | Blinking eyes on crown, house or lamp | Isolated clear tree crown or house front | Indistinct forest |
| D4 | Warm lamp and blooming vines | Clear street, pendant or wall lamp | — |
| D5 | Emoji cover or emphasis lines | Legible sign or traffic light. Use cover on signs, lines on signs or signals | — |
| D6 | Spreading image on a disc | Upward-facing record, coaster, plate or round table | — |
| D7 | Emoji rain fills screen | Phone, computer or TV. Substitutes include mirror (2), window, frame or poster (2), cup or bowl (1–2) | — |
| D8 | Ground emoji or lyrics behind legs | Downward view with passing feet or flat crosswalk, paving or grass | No ground |
| D9 | Glowing type on handheld surface | Leaf, card, book or ticket in hand | — |
| D10 | Human reaction | Clear face or head. Match question to confusion or looking around, sweat to awkwardness, fatigue or panic, emph to surprise, thought to daydreaming, flowers to joy, cuteness or praise, kick to running. Grimace → emph or flowers, turning smile → flowers, staring → question | Tiny figure or unjustified question over a walking back |
| D11 | Animal reaction | Clear animal. Match question to tilting or looking around, zzz to sleep, dizzy to rolling or spinning, hearts to petting, affection or play, hit to collision or freezing, emph to a sudden stop or surprise | — |
| D12 | Vertical “未成年人禁止饮酒” at upper left | Alcohol present | No alcohol |

## Judgment

- Make movement plausible. A punched block can break, a dog can launch a bottle, a mirror can act as a screen and a silly face can earn surprise lines. Without a visible reason keep the score below 2.
- If several moments suit one graphic, record the highest-scoring one or two distinct time windows.
- List lettering, patterns, faces and key action that must stay uncovered in `avoid`.
- Judge mood and imagery from frames alone. A hammock at sunset by the sea suggests 黄昏, 安静/浪漫, 海 日落 夕阳 树 独处. A corgi charging the camera suggests 欢快, 宠物 奔跑 玩耍.

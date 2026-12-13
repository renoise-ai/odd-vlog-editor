<div align="center">

# odd-vlog-editor · Beat-synced travel vlogs

**Give Claude Code, Codex, Antigravity or Grok a folder of phone clips. Pick a track and the agent cuts a glance, a jump or the click of a can to the beat, follows the subject with hand-drawn marks and delivers a vertical MP4.**

[Ready out of the box](#ready-out-of-the-box) · [Features](#features) · [12 templates](#12-templates) · [Techniques](#techniques) · [Install](#install) · [Quick start](#quick-start) · [Renoise](#renoise) · [FAQ](#faq) · [中文](README.md)

</div>

| 12 | 14 | 32 | 14 |
|:---:|:---:|:---:|:---:|
| timed templates | openers | transitions and subject effects | object decorations |

Local editing and rendering require no Renoise account. Examples coming soon.

## Ready out of the box

<div align="center">

Rather not set anything up? Upload your footage to [Renoise](https://renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-en-top-text) and let the agent edit your trip or generate a surreal opening shot.

[Renoise on the web](https://renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-en-top-web)
[Download the Renoise desktop app](https://renoise.ai/download?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-en-top-desktop)
[Renoise mobile app](https://renoise.onelink.me/Gxyb?pid=github&c=official-aini-odd-vlog-editor&af_sub1=readme-en-top-app&af_web_dp=https%3A%2F%2Frenoise.ai%2F%3Futm_medium%3Dgithub%26utm_source%3Dofficial-aini-odd-vlog-editor%26utm_content%3Dreadme-en-top-app)
[Renoise Enterprise](https://enterprise.renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-en-top-enterprise)

**🔥 Limited-time offers on Renoise**

| Advanced annual plan at $504 for year one | Cutting Room cloud auto-editing | Top video models, price per second |
|:---:|:---:|:---:|
| 79% OFF, $42/month | Free for Advanced members | The lowest price anywhere |
| [Subscribe →](https://renoise.ai/pricing?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-en-top-promo-annual) | [Start editing →](https://renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-en-top-promo-cutting-room) | [Compare prices →](https://compare.renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-en-top-promo-compare) |

<sub>Editing in Cutting Room uses no credits. New shots generated while editing are charged as usual. Price comparison covers HappyWan, Seedance 2.5, Seedance 2.0 and MAGI-2.</sub>

[Full price comparison at compare.renoise.ai →](https://compare.renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-en-top-compare-site)

</div>

## Features

- **Select moments.** Find sharp, steady action. If a cat tilts its head and bolts, cut just as it takes off. Group clips from the same time and place to avoid repetition.
- **Cut to music.** Follow the template's beat map, pushes and hard cuts. Match objects to sung words and save bigger movements for the chorus.
- **Anchor graphics.** Let a passerby obscure a title, a question mark follow a cat or words sit on a crosswalk. Skip graphics that lack a plausible target.
- **Check the result.** Review the shot list, coordinates and contact sheets. Choose full-frame 3:4 or a centered card on a black 9:16 canvas. Deliver one MP4.

## 12 templates

| Slug | Canvas | Length | BGM | Opener and graphics |
|---|---|---:|---|---|
| `note-flash` | 3:4 | 18.4 s | Douyin original audio | Yellow 3D title, pinned note and half-beat background cuts |
| `city-collage` | 3:4 | 16.1 s | Douyin original audio | Torn-paper collage, stacked type and a triple punch-in |
| `city-ring` | 3:4 | 14.5 s | 《花田错》 (王睿卓 verse) | City name, orbiting signature and rounded black frame |
| `summer-pov` | 3:4 | 16.5 s | Douyin original audio | Chalk stars burst from a hand, then three quick cuts at the end |
| `beat-relay` | 3:4 | 18.1 s | Douyin original audio | Tracked 3D title, hand-drawn halos and question marks |
| `winter-player` | 3:4 | 16.3 s | 《雨爱》 (DinDin version) | Player capsule with words on screens, hands and leaves |
| `brush-drop` | 9:16 card | 22.9 s | 《梦醒时分》 (cover) | Bouncing brush lettering, expressive cups and a CRT sign-off |
| `river-title` | 3:4 | 22.9 s | 《苏州河》 (薛凯琪) | Sticker letters behind trees, then a subject leads the cut |
| `orange-loop` | 9:16 card | 19.7 s | 《手写的从前》 (周杰伦) | An orange jumps across the cut and the ending loops back |
| `phone-burst` | 9:16 card | 24.5 s | Douyin original audio | Five phone panels fly down the street, followed by a tile flip |
| `fuji-poster` | 3:4 | 16.6 s | 《富士山下》 (陈奕迅) | 3D WeChat cards, a song poster and a retro window |
| `emoji-kick` | 9:16 card | 22.3 s | Douyin original audio | A kicked emoji lands on a sign, then six one-beat cuts close the edit |

Every template can swap its opener, transitions and canvas while keeping its beat map.

## Techniques

- **A openers.** 14 options including pinned notes, notifications, collages and falling brush type.
- **26 transitions and 6 in-shot effects.** 24 B transitions including B19g golden particles and B23 looping, plus 8 C techniques such as subject flashes, holographic clones and shattering.
- **D object decorations.** 14 options including cup faces, windshield eyes and vines flowering around a lamp.

[Full library and shot requirements](references/techniques.md) · [Shooting tips](references/style.md)

## Install

Use an agent that reads `SKILL.md`, inspects images and runs local commands. Python 3.12 is recommended. The example uses Claude Code. Substitute your agent's skills folder, e.g. `~/.codex/skills/odd-vlog-editor` for Codex.

```bash
git clone https://github.com/renoise-ai/odd-vlog-editor.git ~/.claude/skills/odd-vlog-editor
cd ~/.claude/skills/odd-vlog-editor
# macOS
brew install ffmpeg
# Debian / Ubuntu users can use sudo apt install ffmpeg git curl python3-venv fonts-noto-cjk fonts-noto-color-emoji
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash scripts/setup_vision.sh
```

With Xcode Command Line Tools on macOS, setup compiles the Swift helper for Apple Vision. Linux uses MediaPipe and rembg. Advanced recognition runs in a separate environment. The first setup downloads approximately 1.5 GB of models to find objects, track outlines and estimate depth. Without these, some transitions simplify. Activate `.venv` in the skill folder when starting a new shell.

## Quick start

Put your originals in a folder and try this request.

> Use odd-vlog-editor on the phone clips in ~/Videos/trip. Look through the footage and recommend a template for a beat-synced travel vlog. Sign it with my name. Show me the shot list first. Skip the AI opener.

You can ask for changes such as “Use the cat looking back in shot 5.” After preview, find the MP4 in `~/Videos/trip/_odd/out/`. Aim for at least 15 clips of 3–4 seconds each.

## Renoise

Want a full moon to rise behind the corner building? Pick a steady street shot with open sky. Use [Renoise](https://renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-en-renoise) to add the moon to that opening shot and keep the rest of the trip real. See [the AI opener guide](references/ai_hook.md).

Check the [pricing page](https://renoise.ai/pricing?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-en-renoise-promo-terms) for current offer terms.

- **Advanced annual, $504 for the first year** (79% off, $42/month). [Subscribe](https://renoise.ai/pricing?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-en-renoise-promo-annual)
- **Cutting Room cloud auto-editing, free for Advanced members**. Upload your footage and a cloud agent edits it into a finished video with captions, motion graphics and music cut to the beat, then revises it on your notes.
- **Top video models at the lowest price per second anywhere**. See tier-by-tier prices for HappyWan, Seedance 2.5, Seedance 2.0 and MAGI-2 at [compare.renoise.ai](https://compare.renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-en-renoise-promo-compare).

For companies and teams, [Renoise Enterprise](https://enterprise.renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-en-renoise-enterprise) offers enterprise purchasing discounts, dedicated GPU capacity, no training on customer data, Figma and Canva connections and a dedicated contact. Leave your details on the page and we'll reach out.

The agent quotes the credit cost of each generation and waits for confirmation.

| Web | Desktop | Mobile app | Enterprise |
|:---:|:---:|:---:|:---:|
| [renoise.ai](https://renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-en-renoise-web) | [Download for Mac](https://renoise.ai/download?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-en-renoise-desktop) | [iPhone · Android](https://renoise.onelink.me/Gxyb?pid=github&c=official-aini-odd-vlog-editor&af_sub1=readme-en-renoise-app&af_web_dp=https%3A%2F%2Frenoise.ai%2F%3Futm_medium%3Dgithub%26utm_source%3Dofficial-aini-odd-vlog-editor%26utm_content%3Dreadme-en-renoise-app) | [Contact us](https://enterprise.renoise.ai/?utm_medium=github&utm_source=official-aini-odd-vlog-editor&utm_content=readme-en-renoise-enterprise-table) |

## FAQ

**Do I need to trim the footage first?**  
Use the originals. Landscape clips work too. The agent checks the subject stays in the 3:4 crop.

**Can I keep just the code and templates?**  
Yes. Remove the entire `songs/` folder. At render time, templates with a `music_source` URL try to download and trim the track. If the URL is absent or fails, place your authorized, timeline-aligned copy at `songs/<slug>/music.m4a`. Missing lyrics disable lyric effects.

**Can I change the song?**  
The cut points follow the original arrangement. A different beat requires retiming.

**Does local editing use credits?**  
No. If you opt into generation on Renoise, the agent quotes the cost and waits for your explicit confirmation in chat.

## License

The [MIT license](LICENSE) covers the code and code-drawn assets only. See [third-party notices](THIRD_PARTY_NOTICES.md) for fonts, models and dependencies.

**Songs and lyrics in `songs/` belong to their respective rights holders. They are included only for personal, non-commercial template use, are excluded from the MIT license and will be removed on request.**

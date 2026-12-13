---
name: odd-vlog-editor
description: >
  Cut a folder of phone footage into a beat-synced ODD vlog for Douyin. Choose from 12 travel and everyday
  templates, match shots to music and lyrics, then render a 3:4 video or a 3:4 card on a 9:16 canvas.
  Use hard cuts, tracked hand-drawn doodles, cutout stickers, titles behind foreground objects, moving type
  on real surfaces, code-drawn openers and transitions, consistent exposure and a small watermark.
  Deliver an MP4. Optionally edit one opening shot with Renoise. Trigger on ODD vlog, 卡点 vlog, travel vlog edit,
  Douyin vlog template, odd 风格, odd 剪辑, 剪个 odd, 用 odd 风记录生活 or 把这些素材剪成 odd.
---

# ODD vlog editor

The user provides raw clips and chooses a template. Inspect the footage, plan the edit and check the result. The template supplies the soundtrack, cut points and default graphics. Read [the style guide](references/style.md) first and apply it throughout.

Run commands from this skill's folder in a local terminal with Python, FFmpeg and the packages in requirements.txt. On macOS use Vision. On Linux use MediaPipe and rembg for the same detection output. For the first edit, run `bash scripts/setup_vision.sh` once (about 1.5 GB of models). It finds objects by name, including traffic lights, tea cups and signs, segments and tracks their contours frame by frame, and estimates depth. This enables subject-first and lingering cuts and titles behind objects. Without it, use simpler alternatives such as a white flash or dissolve. Other editing steps still work.

**Templates and techniques are independent.** Keep the music and beat timeline, then override the opener, transitions, graphics or canvas in the plan. See [technique IDs](references/techniques.md).

## Choose one of 12 templates

| ID | Pace | Seconds | Slots | Footage | Opening and treatment |
|---|---|---:|---:|---|---|
| `note-flash` | 144 BPM | 18.4 | 27 | Street details, small objects | 3D title, pinned note over half-beat cuts |
| `city-collage` | 136 BPM | 16.1 | 20 | Daily life, food, pets, shops | Collage and two-line signature, triple punch-in on one clip midway |
| `city-ring` | 136 BPM, follows phrasing | 14.5 | 19 | Trips and landmarks | City name, 3D orbiting signature, rounded black border |
| `summer-pov` | Even 0.77 s cuts | 16.5 | 24 | Hands, feet, pocket objects | Chalk stars burst from a hand, dark high contrast |
| `beat-relay` | 92 BPM, one cut per beat | 18.1 | 24 | Pets, people, everyday details | 3D title |
| `winter-player` | 76 BPM, slow | 16.3 | 17 | Quiet winter moments, close-ups of hands | Now Playing capsule and lyrics embedded in the scene |
| `brush-drop` | 96 BPM, mostly one beat | 22.9 | 24 | Drinks, desserts, pets, daily life | Falling brush lettering, 9:16 card |
| `river-title` | 117 BPM | 22.9 | 24 | People, streets, trips | Occluded title, next person appears early |
| `orange-loop` | 92 BPM | 19.7 | 22 | Pets, streets, autumn details | A bouncing orange hits the next subject, 9:16 card |
| `phone-burst` | 152 BPM, very fast | 24.5 | 25 | Streets, people, shows | Notifications fly out of the street, 9:16 card |
| `fuji-poster` | 92 BPM feel, slow | 16.6 | 19 | Travel, handheld objects, vehicles | 3D WeChat pop-up and song poster |
| `emoji-kick` | 86 BPM, ends on single beats | 22.3 | 35 | Outdoors, pets, streets | Emoji kicked onto a sign, 9:16 card |

Before selecting footage read each slot's `want` (shot hint), `cue` (symbol), `trans_in` (incoming transition) and `effects` (subject and object graphics) in `templates/<id>/template.json`. Load the template through `common.load_template` to include timed lines, display variants and graphic text from `songs/<id>/lyrics.json`. Word timing in `lyrics_words.json` comes from a local transcription. Check against the lyrics, especially for Cantonese and fast songs. Without the song pack skip lyric graphics. For audio, use the template URL if present or ask for the user's copy at `songs/<id>/music.m4a`.

## Workflow

Keep a stable working folder at `<footage>/_odd/`. Below, `<work>` means that folder. Replace placeholders and quote paths that contain spaces.

### 0. Ask one question at a time

1. Where is the footage folder?
2. Which template? If unsure, do step 1 first. Recommend `summer-pov` for first-person shots, `beat-relay` for people or pets, `note-flash` for small street details, and `winter-player` or `city-ring` for fewer than 15 clips.
3. What name goes in the title (“名字 Moment”) and watermark?
4. Ask for applicable extras. Get the city for `city-ring`. Offer three editable lines for `note-flash` (default “我平凡 / 也更爱自由 / 名字.”). An optional aside in `winter-player` goes in slot 10. Omit it if none is given.
5. Offer a surreal Renoise opener. Default off. It costs credits. Follow [the AI opener guide](references/ai_hook.md).

### 1. Inspect the footage

```bash
python3 scripts/ingest.py <footage> <work>
```

Ingest scores sharpness, subject action, shake and exposure. It makes contact sheets in `<work>/sheets/Cxx.jpg`. Every 0.5 s, `sharpness.py` also measures absolute sharpness and brightness at full resolution and records internal cuts, whips and zoom jumps common in montages. Rerun when footage arrives. Existing IDs, measurements and plans remain valid. Append notes only for new clips.

**Read every sheet.** Record the contents once in `<work>/footage_notes.json` and reuse them.

```json
{"C01": {"subject": "Orange cat rolling on stone paving", "action": "1.2-2.0s rolls over", "text_in_frame": "", "pov": false,
         "kind": "pet", "good_moments": [1.2, 3.5], "anchor_hint": "head just above center",
         "objects": ["cat"], "subject_clear": true, "foreground": false, "plane": "地面石板", "camera": "fixed", "quality": "good"}}
```

Set `subject_clear` for a distinct silhouette covering at least 15% of the frame, useful for cutouts. Mark trunks, posts or railings as `foreground` for occluded titles. Record writable ground, walls or screens in `plane`. Use these to pick techniques. Use only `person`, `pet`, `object`, `food`, `sign` (signs or existing type), `scenery`, `pov_hand`, `pov_feet` or `vehicle` for `kind`.

If there are fewer than half as many clips as slots, warn about reuse. Suggest extra shots using the end of the style guide or recommend a shorter slot list.

Build these two resources only when footage changes.

```bash
python3 scripts/scene_group.py <work>
python3 scripts/profile_footage.py sheets <work>
cp references/profile_agent.md <work>/profile/README_agent.md
```

Group scenes within 200 metres and 20 minutes in `scenes.json`. The second command writes time-labelled frames at 0.5 s intervals and event summaries to `profile/sheets/`. Assign batches to 4–5 subagents using the copied instructions. Each writes `profile/<clip-id>.json` with action, shot scale, light, place, mood, energy and controlled imagery for each 2 s span, plus suitable graphics, targets, timing, score, motivation and areas to avoid such as cup lettering or faces. Run `python3 scripts/profile_footage.py check <work>`, correct errors and run `python3 scripts/profile_footage.py merge <work>` to make `footage_profile.json`. Use this profile as the authority. Object-bound graphics require a score of at least 2.

### 2. Arrange the edit

```bash
python3 scripts/orchestrate.py <work> <id> --name <name> [--city <city>] [--card "line1/line2/signature"] [--caption "aside"]
```

The orchestrator calls `index_footage.py` and reuses `<library>/index/` for unchanged clips. It detects and tracks objects at 3 fps, noting acceleration, sudden stops, impacts, entry and exit, and camera stability.

- List object, area, action timing and subject requirements for every opener, transition, effect and decoration. Pick indexed matches, working back from the beat to align the action. Give the slots with fewest options priority.
- Recheck picks with the renderer's detector. Try another clip, then a related treatment (e.g. move cartoon eyes from a car to a tree crown), then omit it.
- Keep each original cut, including hard cuts. Stay within the original graphic count, allow each animation to finish and keep object graphics off adjacent slots.
- Use each scene once. Group clips from the same time and place and generated shots with their source. Treat a three-step punch-in and a closing loop as one shot each. Flag shortages and suggest more footage or fewer slots.
- For character cups, windshield eyes, shattering or kicks, require a profile score ≥2. Follow real action when choosing symbols and variants. Move the effect to a better matching shot if necessary.
- Use imagery, mood and vocal energy per line in `songs/<id>/lyric_tags.json`. Pair quiet sections with stillness, choruses with movement and endings with sunsets or departing figures. Vary shot types. Use each graphic at most 3 times.
- For multiple edits share `--usage <record.json>` so later edits prefer less-used scenes. For footage already exposed darker in camera, pass `--keep-exposure` to avoid a second exposure drop.
- Reject shots that would exceed `sharpness.BLUR_MAX` in output pixels after enlargement. Combined jump, slow push and camera zoom must stay within the clip's sharpness limit. Rank dim shots lower, reject unreadable ones and never straddle an internal cut.
- If a lyric cannot go on a leaf, card or crosswalk, keep it on the cleanest patch of the image. Place template lyrics and asides to suit the footage. Omit lyric treatments when lyrics are missing.
- Write a `focus` box per slot. Zoom around the subject, limiting strength by size. Filter out fine handheld shake while preserving pushes, pulls, beat punches and whips. After changing a clip or in-point, run `python3 scripts/orchestrate.py <work> <id> --refocus` to refresh boxes only.

Review `<work>/edit_plan.json`. Each slot's `why` explains the shot, lyric and mood match, treatment and reasoning. The same information prints in the terminal and in `<work>/orch_table.md` for user review. If indexing is unavailable, the planner falls back to `scripts/plan.py` and visual scores.

Check the meaning yourself. Detection sees objects and movement but can miss the situation. Remove an angry mark from a smiling coffee drinker. After manual edits go straight to preview. Re-running full orchestration overwrites the plan.

### 3. Refine the plan

Compare each slot with its `want`, loaded lyrics, footage notes and the style guide. Edit the plan in place using this excerpt as a guide.

```json
{"template": "note-flash", "name": "ODD", "card": ["我平凡", "也更爱自由", "ODD."], "caption": null, "city": null,
 "hook": {"at": [0.5, 0.18], "angle": -6, "width": 0.6, "track": false},
 "card_at": [0.5, 0.42],
 "slots": [
  {"i": 7, "clip": "C05", "in": 2.4, "crop": [0.5, 0.45], "zoom": 1.0,
   "overlays": [{"kind": "burst_lines", "at": [0.46, 0.3], "t": 0.15, "track": true, "scale": 1.0}]},
  {"i": 11, "clip": "C02", "in": 0.8, "crop": [0.5, 0.45], "zoom": 1.0, "text_at": [0.5, 0.4], "overlays": []}
 ]}
```

- `clip` and `in` select a clip and the second when action starts. Slot duration is fixed. `crop` is the normalized x/y center (0–1) of a 3:4 crop from landscape. Set `zoom` above 1 for punch-ins.
- Set `motion_strength` per slot or globally. Default 1 matches the reference. Reduce to 0.5 or 0 for shaky shots or soft digitally enlarged distant subjects.
- Review initial `overlays` from `decorate.py`. See the style guide for `kind`. Both `dashed_outline` and `cutout_pop` (a white-edged flying sticker) take a `mask` path. Position `at` in 0–1 coordinates just above the head or on the object's upper edge. Set `t` in seconds within the slot, `track: true` for motion and `scale` for size. Give `handwrite_word` both `text` and `color`. Delete poor matches.
- `text_at` positions lyrics, an aside or large signature, especially in `winter-player` and `city-ring`.
- Any template can use the opener library. Change `hook.type`. A3 uses sticker `text` (song title by default) behind foreground. A4 drops brush `text` (first 3 characters of line 1). A5 launches 🍊 from `at` onto an animal or person in shot 2. A6 kicks an emoji from a ball or small object onto a sign. A7 bursts out of a deep street. A8 shows WeChat cards (`texts`). A8b floats a product PNG from track `image` or plan `product_image`. Otherwise cut out the first handheld item. If incomplete, leave only the cards. A9 closes bars around a song poster and lets the subject break out (`song`, `artist`, `subtitle`, `line`, `year`). A10 flips a closing retro window into the next shot. A11 sends a player from a hand onto the next object. A13 builds a collage. Legacy `title_3d`, `title_stack`, `city_ring` and `now_playing` remain available.
- Set `hook.t0` and `hook.t1` in seconds. Add more timed `tracks`, e.g. `{"id":"A9","t0":5.2,"t1":6.4}`. Motions follow frame measurements. `hook.at`, `angle`, `width` control placement, tilt and width fraction. For `winter-player` position the player. For `city-ring` use `ring_at` for the object the signature orbits. Set `hook.behind: true` for passing people, trunks or street lamps to cover the title.
- Object graphics in `scripts/decor/` share this interface. Template D effects attach automatically. A plan track could be `{"id":"D2","t0":1.1,"t1":2.2}`. D1 cup or bottle faces use `variant` cry / angry / kawaii / xd / wow / listen / crab / rim / burst or auto-select by state. D2 windshield eyes, D3 tree/house/lamp eyes, D4 lit lamp with lightning, vines and flowers, D5 sign emoji or lines, D6 round record spread, D7 orange rain inside a screen, mirror, frame or cup, D8 ground (`mode` lyric / emoji / sticker), D9 glowing words or widget on a handheld item, D10 human and D11 animal reactions (set `kind` or infer from action), D12 “未成年人禁止饮酒” for alcohol, D13 chalk stars and D14 cutout stickers. Try a substitute object, otherwise skip and check the logged branch.
- Use `until` for the first few seconds only. **Remove before final output.** Set `canvas` to `"3:4"` for full frame or `"9:16_card"` for a centered 3:4 picture on black. Omit for the template default.
- Key `transitions` by the incoming slot, e.g. `{"5":{"id":"B12","frames":16}}`. Default to template cuts. Set `template_transitions: false` to use hard cuts throughout. See the B table for B1–B23, B19g and the C table for C4/C7. B1 accepts `ghost`, B12 `mode` rise / fade and B14 `exit` fade / up / down / left / squash. Prefer `subject_clear: true` on the relevant side. Failed cutouts revert to simpler versions marked “→” in the log.
- Slot `effects` use local seconds, e.g. `[{"id":"C1","t":0.3}]`. C1 red hit (`style: deep`, `ghost`), C2 white flash, C3 hologram clones, C5 clone trail, C6 falling fragments and C8 rotation (`mode` roll / swing). Inherit template effects unless `template_effects: false`.
- Automatic masking tries the requested category, then people or animals, then the closest central object. Include cups and phones held in hands. Override a wrong pick with `masks.subject.box`. Under `masks` use `{"subject":{"box":[x0,y0,x1,y1]}}` or `{"fg":{"labels":["person","tree trunk"]}}` for occluders. See English labels in `scripts/perceive.py` VOCAB.
- Put an overlay behind foreground with `"z":"behind"`. For tracked perspective, give `plane` four [x,y] points clockwise from top left. Combine `"kind":"plane_text"` with `text` for a floor or wall.

Run `python3 scripts/preview_slots.py <work>`. Inspect `slots_01.jpg` and subsequent sheets. Each 3:4 crop has a 0.1 grid and red crosses at planned positions. Check that crosses sit above heads. Adjust `at` and **regenerate to confirm every change**.

### 4. Preview and check

```bash
python3 scripts/render.py <work> --preview
python3 scripts/qa.py <work>/out/<filename>_preview.mp4 <id>
```

Inspect every QA sheet. Cells show actual seconds and slot numbers. Check for incorrect shots, black frames, repeated adjacent images, drifting optical flow (disable `track` or reposition), titles, notes or lyrics covering subjects or going off-frame, inconsistent brightness or color, blocks and washed-out images. Automatic calibration targets the reference. Replace overexposed or noisy sources. Return to step 3 and preview again if needed. Stills cannot verify sound or motion. Rely on frame-measured timing and ask the user to confirm the rhythm on playback.

### 5. Deliver the MP4

Run `python3 scripts/render.py <work>`. Give the user the finished path in `<work>/out/`, template, song, weak slots and concrete reshoot suggestions.

## Optional surreal opener

Follow [references/ai_hook.md](references/ai_hook.md). Edit 4–30 seconds of source with Seedance 2.5. Quote with `estimate_cost` and wait for explicit approval in conversation before generation. Register the result via `scripts/add_clip.py` and place it in the opening slot.

# ODD style guide

Based on 9 finished edits (5 in the core series) and 4 tutorials.

## The look

Phone-shot fragments of city life in vertical 3:4. Hard-cut every 2 beats. Put the strongest graphic in the first second, then add a few jittery hand-drawn marks above subjects. Aim for a darker, subdued, crisp picture, a tiny bottom watermark and almost no captions.

## Core rules

These describe the base style. Follow the chosen template for explicit exceptions such as cards, transitions, longer songs and watermark settings.

| Element | Rule |
|---|---|
| Picture | 3:4 at 1080×1440. Even on a 9:16 canvas keep the image itself 3:4. |
| Duration | Typically 14–22 s. Match the template's music length. |
| Rhythm | Cut on drums, usually every 2 beats (0.6–0.9 s per shot). Add a run of half-beat flashes near the start or finish. |
| Transitions | Hard cuts only in the base style. No dissolves or transition effects unless the template calls for them. |
| Tone | Change exposure only. Leave white balance, saturation, contrast, highlights, sharpening and tint alone. Avoid highlight-lifting curves that harden contrast, oversaturate blue skies and seas, and destroy the hazy feel. Lower the entire edit uniformly as if less light entered the camera. The code targets reference midtones within 0 to −1.7 stops. Override with plan field `exposure_ev`. Use `--keep-exposure` during orchestration if the material was already darkened in camera. |
| Motion | Apply the reference slot's measured frame-by-frame zoom, rotation and translation, including slow pushes, abrupt beat punches and rotating pullbacks in flash sequences. |
| Watermark | Tiny, centered at the bottom throughout. |
| Text | No speech subtitles. Limit type to the title, lyrics or one aside. |

## Shot selection

1. One subject doing one small thing per shot, e.g. a cat rolling, a hand pulling a tab, a server sliding coffee over or a child stepping down. For empty views use clean framing such as sky, ground or a narrow lane with perspective.
2. Prefer the 0.5–1 s from the start of a small action through its finish. Otherwise choose the steadiest moment.
3. Favor existing text and graphics on storefronts, murals, standees, street signs and tray liners. Let the location supply the words.
4. Interleave 2–5 first-person shots looking down at a handheld item or at your feet.
5. Vary adjacent shots in scale, color and distance. Avoid consecutive use of a clip except for planned punch-ins.
6. Match lyrics literally where possible. For “杂货店” use a shop sign, for “可乐” a can opening and for “甜” an ice cream.
7. Echo the opening object at the end, e.g. the same leaf or pocket toy.

## Overlays

Match the reference density. Aim for about 10 accents in `note-flash` and `beat-relay`, 5–7 elsewhere. Never decorate three shots in a row. Hold each mark until its shot ends.

Anchor marks to moving subjects. Place questions, anger, scribbles and halos above the head, rays on the upper edge, and cartoon eyes where a vehicle or cup would have a face. Follow motion. Never park these in a screen corner.

| Subject | Good choices |
|---|---|
| Adults, children | `anger`, `scribble`, `sweat`, `question` |
| Pets, animals | `burst_lines`, `halo_stars`, `question`, `qqq` |
| Figurines, statues | `question`, `burst_lines`, white triangles `white_ticks` |
| Vehicle fronts, cups, boxes | `cartoon_eyes`, `burst_lines` |
| Small ground markings, flowers | `heart_burst`, `handwrite_word` |
| Raised hands, pocket items | `sparkle_stars` |
| Cups, food, fruit | `kaomoji`, `sparkles`, `burst_lines` |
| Cats, dogs, cows | `speech` (“喵~” / “汪!” / “哞~”), floating `hearts` |
| Sky or sunset | Outlined `clouds`, `sun_rays` with automatic sun location |
| Vehicles, walkers | `speed_lines` alone or with cartoon eyes |
| Clearly outlined pets or objects | White `dashed_outline`. For people try the flying white-bordered `cutout_pop`. |

Remove the symbol if no subject suits it.

## Opening hook

- Put the yellow 3D “名字 Moment” in empty sky, ground or wall space. Tilt −10° to −4° to stand in the scene. Enable `track` for moving subjects.
- In `note-flash` keep the note fixed slightly above center while the background changes every half beat. Use sky, trees, walls and roads. Avoid crowds.
- If appropriate and explicitly approved, try [a surreal Renoise shot](ai_hook.md), a hallmark of the strongest openings.

## When more footage is needed

- Lock exposure with a long press and drag down 1.3–1.7 stops to protect highlights.
- Use 2× for cleaner backgrounds. Shoot 1080p at 60 fps.
- Hold or slowly push for 3–4 s per shot. Move around static objects and keep still for moving subjects.
- Try cooking, passing traffic, swaying trees, markets, children, pets, footsteps, handheld objects and street lettering.
- A 16–18 s edit needs 20–28 distinct shots. Prepare at least 15 clips.

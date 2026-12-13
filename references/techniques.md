# Technique library

Use these IDs in `hook.type`, `transitions`, `effects` and `tracks`. Parameters follow frame-by-frame measurements. The source column identifies the example by public slug or numbered study. Choose a treatment whose requirements match the footage. When a requirement fails, use a related fallback where possible.

A1–A12 are available, plus A8b and A13. A1 (`title_3d`), A2 (note card) and A12 (`now_playing`) use the original renderer. The remaining openers live in `scripts/openers/`. B1–B23, B19g, C4 and C7 are transitions. C1, C2, C3, C5, C6 and C8 run inside shots. The renderer supports E1 canvas, E2 watermark, foreground occlusion (`z: behind`, `hook.behind`) and surface text (`plane`, `plane_text`). E4 is in progress. The arrangement log labels unimplemented template graphics “✗未实现”.

## A. Openers for any template

| ID | Motion | Source | Requirements |
|---|---|---|---|
| A1 | Tracked 3D title behind foreground | 07 | Any, best with foreground |
| A2 | Fixed kraft-paper note over half-beat background cuts | 07 | Any |
| A3 | Three individually tilted white letters with heavy offset black outlines drop, spread, hover, gather and fly out between layers | river-title | Any, ideally trunks or people for occlusion |
| A4 | Brush lyrics fall from above, squash, bounce, collide and cast ground shadows | brush-drop | Landing surface low in frame |
| A5 | 🍊 springs off the ground, exits, drops onto the next subject, flashes red for 5 frames and raises 3 anger marks | orange-loop | Animal or person in shot 2 |
| A6 | Animated emoji covers a football, flies with the kick across the cut and covers a sign | emoji-kick | Ball or small round object, then a street or shop sign |
| A7 | Five phone panels (call, music, focus, WeChat, low battery) fly from the vanishing point in sequence, locked to the push-in | phone-burst | Street with depth, otherwise start at center |
| A8 | Two stacked 3D WeChat cards pop from the phone and pulse | fuji-poster | Phone preferred, optional |
| A8b | Product flies in, floats and sways | fuji-poster | Product PNG or complete handheld item |
| A9 | Three-column song poster with big title, English subtitle, artist and year. Bars close to a landscape window and the subject breaks out | fuji-poster | Clean silhouette |
| A10 | Retro Windows frame flashes white. Cut on the exact close click, then flip and shrink into an object in the new shot | fuji-poster | Any |
| A11 | Now Playing widget jumps from a waving palm across the cut, lands on a leaf and flies away with it | river-title | Raised hand then handheld item, otherwise fixed pop-up |
| A12 | Lyric player bar | 10 | Any |
| A13 | Torn white-edged layers enter, blue sky becomes flat navy, gradient sun rises behind clouds, title sits between them and birds pass | 01 | Large blue sky in top half of first shot, otherwise title alone |

## B. Transitions

| ID | Motion | Source | Requirements |
|---|---|---|---|
| B1 | Dissolve over 6–11 frames with optional ghosting | river-title, orange-loop, fuji-poster | Any |
| B2 | Fade from black, fade to black or gradually blur the ending | Several | Any |
| B3 | 9-frame RGB glitch with offset channels and horizontal bands | orange-loop, emoji-kick | Any |
| B4 | Corrupt mosaic of alternating random blocks for 8 frames | phone-burst | Any |
| B5 | 11-frame light leak from deep red through blown pink-purple and orange-red streaks to fading warm brown | emoji-kick | Any |
| B6 | White flash as the outgoing shot shrinks into a rounded lower-left inset | emoji-kick | Any |
| B7 | Fade in a 3×3 grid, then flip tiles randomly to reveal the next shot | phone-burst | Any |
| B8 | Previous shot shrinks into a vinyl center hole as the sleeve slides in and out | fuji-poster | Any |
| B9 | Expanding window mask with dissolve | fuji-poster | Any |
| B10 | Digital impact push continuous across the cut | fuji-poster, 07 | Any |
| B11 | Cut at peak whip speed or add directional blur | 07, emoji-kick | Any |
| B12 | Incoming cutout fades or rises before the background switches | river-title, orange-loop, fuji-poster, phone-burst | Clear incoming subject |
| B13 | Hold foreground while changing backgrounds up to 3 times on beats | fuji-poster, emoji-kick, phone-burst | Large subject or handheld object |
| B14 | Outgoing cutout lingers, fades, floats up, slides down or squashes horizontally | river-title, emoji-kick, phone-burst | Clear outgoing subject |
| B15 | Outgoing cutout rotates and shrinks into a similar object | phone-burst, fuji-poster | Receiving object, otherwise aim at center |
| B16 | Freeze with torn white sticker edges, then collapse into a TV shutdown line | phone-burst, orange-loop | Clear outgoing subject, poster or frame |
| B17 | Disappear in three stages with pixel streaks, laser outline and holographic fill | phone-burst | Same as B16 |
| B18 | Melt in ripples and sink | phone-burst | Same as B16 |
| B19 / B19g | Subject disintegrates into drifting particles / golden particles burn away foreground | orange-loop, phone-burst | Same as B16 |
| B20 | Carry an outgoing shape across the cut and fill it with noise | orange-loop | Distinct outgoing graphic |
| B21 | Push into a flat poster or magazine, flip and glow into the next shot | emoji-kick | Flat object in outgoing shot |
| B22 | Hide cut in a passing post, page turn or matching action. Code finds the best instant | river-title, orange-loop, brush-drop | Actual crossing foreground or fast motion |
| B23 | Append footage from before the opening in-point to create a seamless loop | orange-loop, emoji-kick | Long enough opening clip |

## C. Subject effects and transitions

These use frame-level contours where needed. Put C4 and C7 in transitions.

| ID | Motion | Source |
|---|---|---|
| C1 | Red impact flash for 5–7 frames with optional red ghost | orange-loop, emoji-kick |
| C2 | Flash the subject alone white for 1 frame twice, 6 frames apart, 2–3 frames after the drum | river-title |
| C3 | Two holographic copies split left and right and reunite as a colored rim on the beat | phone-burst |
| C4 | Incoming person approaches in the outgoing shot as a flat gray silhouette | phone-burst |
| C5 | Nine clones scale up in sequence toward camera. Cut at maximum size | emoji-kick |
| C6 | Crack, flash color for 1 frame, hinge fragments outward and drop under gravity, leaving a black hole | brush-drop |
| C7 | Cycle grayscale, streaked and duotone silhouette fills, then sink away | emoji-kick |
| C8 | Accelerating slow roll inside the shot with a 4-frame whip wind-up | phone-burst, fuji-poster |

## D. Graphics by detected object

| ID | Object | Treatment | Source |
|---|---|---|---|
| D1 | Cup, bottle, product | Crying, angry, kaomoji or XD face fitted to four corners. S-shaped arms, white-dot leader and capsule name tag, price tag, torn note, rim sitter or headphone figure on lid with sound waves | brush-drop, orange-loop, emoji-kick, 07 |
| D2 | Vehicle front | Windshield eyes with V brows open from a squint on beat. Study 07 uses two separate flat white circles with thick reddish-brown brows (`style=round_brow`) | fuji-poster, phone-burst, 07 |
| D3 | Tree crown, house, light or pole | Two large soft white eyes form a face and blink on beat | emoji-kick |
| D4 | Lamp | Warm light appears in one frame with lightning, then a vine draws itself and flowers bloom one by one | orange-loop |
| D5 | Traffic light, street or shop sign | Cover the sign with an emoji or add emphasis lines | emoji-kick |
| D6 | Turntable, coaster, plate or round table | Perspective graphic spreads from center, contracts to 88% on beat and rebounds | phone-burst |
| D7 | Phone screen | Emoji rain piles up inside. Notification cards pop out | orange-loop, fuji-poster |
| D8 | Ground | Track a grounded emoji, print words on crosswalks or lane lines behind passing legs, or pulse a solid chalk heart. Also receives displaced leaf and kicked lyrics | orange-loop, fuji-poster, winter-player, summer-pov |
| D9 | Handheld leaf or card | Glowing words follow surface perspective or a widget lands and moves with it | orange-loop, river-title |
| D10 | Person | Sweat spray, question, thought cloud, emphasis lines, white flower crown or lyrics kicked out while running | 07, brush-drop, orange-loop |
| D11 | Animal | Red impact, anger, rotating question straightening up, sleeping Z, dizzy smoke or pixel heart health bar | orange-loop, brush-drop, emoji-kick |
| D12 | Alcohol | Vertical “未成年人禁止饮酒” at upper left | fuji-poster |
| D13 | Hand or small handheld item | Hollow chalk stars burst, grow and drift away with grainy edges and strokes about 15 px wide | summer-pov |
| D14 | Clear object, pet or person | Hand-cut angular white sticker flies in with horizontal blur, pins to screen and disappears when the real object reaches it | city-collage |

## E. Canvas and finishing

- E1 centers a square- or round-cornered 3:4 picture on a black 9:16 canvas. The first 6 studies used full-frame 3:4. The second 6 explored the card layout. Follow each template's current canvas.
- E2 adds black rounded borders and a handwritten or geometric signature. See `overlays.watermark`. The template's `look` controls size, position and wording.
- With `end_fade`, lower brightness linearly across the final frames while preserving watermark brightness.
- E3 (`end_crt`) uses barrel distortion, a blue scan band and horizontal compression. Leave only the final subject, then darken with a white spark.
- E4 pixel-game hearts and dialogue bubbles remain in development.

## F. When the footage cannot support the effect

| Requested shot | Constraint | Substitute |
|---|---|---|
| Next scene through an opening door | Real door motion required | Nine-tile flip or mosaic |
| Same prop passed between shots, e.g. mural cat catches a thrown cup | Requires planned shooting | Fly a cutout in, shrink and fade |
| Mural cat opens its eyes and laughs | Requires generation outside the edit | Skip |
| Heat-sensitive heart card or hand-drawn bee on receipt | Physical props | Animate saturation over sticker area or draw a vector doodle stroke by stroke on a plane |
| Foreground parallax or passerby wipe | Real sideways move or passerby | Depth-based 2.5D parallax or hard wipe |

Many shots were staged for an effect. A blue cup catching a flying tram in the next shot still needs the right cup in the right place.

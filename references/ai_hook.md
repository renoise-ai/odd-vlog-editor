# Optional surreal opening shot with Renoise

This costs credits. A striking first second might reveal a moon behind a building, a giant phone control panel on a street or a paper fish swimming across the frame. Sky masks, multiple layers and perspective are hard to reproduce with cutouts alone. Edit one of the user's own shots.

## Workflow

1. Pick a steady opening with a clear subject and sky or generous empty space. Create `<work>/ai/`. Extract 4–6 s around the in-point. Seedance 2.5 edit mode needs 4–30 s of source video. For example, start 1 s before the in-point and take 5 s.

   ```bash
   ffmpeg -ss <in-point-minus-1> -t 5 -i <source> -c:v libx264 -crf 16 -an <work>/ai/hook_src.mp4
   ```

2. Upload hook_src.mp4 with Renoise MCP `upload_files`. Keep the material ID.
3. Call `load_skill model-routing`, then `list_models` for current parameters. For existing footage choose Seedance 2.5 with one `reference_video`, `ratio=adaptive` and `duration=-1`. Avoid Wan 3.0 for this edit because it cannot edit video.
4. Write a Chinese prompt describing just one addition and its movement. Keep everything else intact.
5. Call `estimate_cost`. Show the user the credits, balance, prompt and model parameters. **Wait for explicit agreement in the conversation before calling `create_tasks`.** A host tool approval dialog does not count.
6. Wait with `wait_tasks`, then `download_results` into `<work>/ai/`. Register with `python3 scripts/add_clip.py <work> <downloaded-video> --id AI01`. Replace opening slot #0 with `AI01`. Set its in-point to the best 1 s of the effect.
7. Overlay the usual title. If the shot already feels full, move it one slot later or drop it.

## Single-element prompt examples

| Base shot | Prompt |
|---|---|
| Sky with buildings | 保持原视频的画面、运镜和光线不变。一轮巨大的明黄色满月从画面右侧高楼后面缓缓升起，被楼挡住下半部分，升到画面右上方后停住。写实质感，和原画面的光线一致。 |
| Street | 保持原视频不变。一个巨大的半透明 iOS 控制中心音乐卡片像立牌一样立在街道中间，有正确的透视和地面阴影，行人从它前面走过。 |
| Indoor table | 保持原视频不变。一张白纸从画面上方飘下来，在空中折成一条发着蓝白光的纸鱼，游过画面。 |
| Clouds | 保持原视频不变。画面里最大的一朵云慢慢长出两只猫耳朵，像一只趴着的白猫。 |

## Limits

Use just one generated shot per edit, at the beginning. Keep the middle entirely real. The effect depends on ordinary life with a little magic. If generation fails or moderation rejects the request, tell the user what happened. Do not retry with another model.

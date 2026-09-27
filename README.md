# theia — volleyball video analysis (first try)

Takes a volleyball video from a fixed camera and produces:

- **player tracking**: every player on court, with team and (when readable) jersey number
- **a bird's-eye video**: court map with players, the ball and landing spots, next to the annotated source video
- **a stats sheet** (`stats.xlsx` / `stats.csv`): points, kills, attacks, attack errors, hitting %, aces, serves, service errors, block points, block touches, digs, receptions, reception errors, sets, errors, per player plus team totals, and a rally-by-rally log with the running score

## Quick start

```bash
uv venv && uv pip install -e '.[dev]'          # CPU is fine, GPU is much faster (--device cuda:0)

theia calibrate game.mp4 -o court.json          # click the court corners once per camera position
theia run game.mp4 --court court.json -o out    # detect -> analyze -> render
```

To try it quickly, process a short clip first: `--start 0 --end 900` (30 s at 30 fps) and `--no-ocr`.

Outputs in `out/`:

| file | contents |
|---|---|
| `birdseye.mp4` | annotated source video beside the court map (`--map-only` to drop the source) |
| `stats.xlsx` | sheets `players`, `rallies`, `touches` |
| `stats.csv`, `rallies.csv`, `touches.csv` | the same data as CSV |
| `player_tracks.csv`, `ball_track.csv`, `contacts.csv` | per-frame intermediate data, for debugging and tuning |
| `detections.csv`, `balls.csv`, `ocr.csv`, `meta.json` | stage-1 cache |

## Footage filmed from behind the endline with a camera that moves between sets

Example: GoPro on the floor behind the endline, carried to the other end when the teams change sides (in `GX013416.MP4` the change is at 8:27–8:55). The camera is in a different place before and after the change, so each part needs its own calibration. Always click the **half nearest the camera as side A**, so your team is `A` in both parts and the stats merge cleanly:

```bash
V=~/Downloads/GX013416.MP4
theia calibrate $V --frame 5:00  -o court1.json   # green lines = volleyball court; click all points you can see
theia calibrate $V --frame 15:00 -o court2.json

theia run $V --court court1.json --end 8:27   -o set1
theia run $V --court court2.json --start 8:55 -o set2
theia merge set1 set2 -o match                     # match/stats.xlsx
```

With 6 or more clicked points, the GoPro's lens distortion is fitted automatically. Check the saved `court1.png` overlay: the yellow lines should sit exactly on the court lines.

## How it works

```
1 detect (slow, cached)            YOLO people + ball, full frame + upscaled far-court band
                                   ByteTrack, appearance embeddings + shirt colour, jersey OCR (PARSeq)
2 analyze (seconds)                identity: fragments -> roster slots (see below)
                                   Kalman/RTS smoothing of every player (jumps held, gaps bridged)
                                   ball track (static false positives removed) -> contacts
                                   whistles from the audio close rallies; next serve names unseen winners
                                   rallies -> actions -> points -> stats; 3-D ball flights between touches
3 pose (short)                     YOLO-pose only around contacts: whose hands were at the ball,
                                   overhead vs forearm touch; then analyze again
4 render                           source video + bird's-eye map (smoothed dots, ball shadow + height)
```

`theia run` does all four. Stages can be re-run on their own; `analyze` takes seconds.

### Player identity (object permanence)

The tracker restarts players under new IDs after every occlusion or exit. `identity.py` links
the fragments offline over the whole segment:

- **not a player**: rarely inside court + free zone, seated (box aspect) off court, or stationary off court (line judges, up-referee, bench, spectators);
- **team**: side of the net when a fragment clearly stays on one side, else jersey-colour cluster (libero shirt = its own cluster, mapped by side);
- **slots**: fragments are merged by appearance + shirt colour + motion plausibility, never when they are visible at the same time, always when they carry the same confident jersey number; at most 9 slots per team (6 + libero + subs) and never more than 6 shown per team per frame.

Name the slots by hand for perfect labels (`theia roster out --court court.json`, fill `out/roster.json`, re-run `analyze`).

### Volleyball logic (`theia/events.py`)

- **Serve**: a rally opens with a touch by a player at or behind their endline. If the server bounces the ball first, or catches and tosses it, that isn't taken as the serve; only the final hit counts.
- **Possessions**: consecutive touches by one team. The first touch after a serve is a *reception*, and the first touch after an attack is a *dig*. The last touch that sends the ball over is an *attack*, and the touch before it is a *set*. A first touch within 1.5 m of the net right after the ball crosses is a *block*.
- **Point**: on a floor landing, if the ball lands in, the team on that side loses the point. If it lands out, the team that touched it last loses.
- **Credits**: an unreturned serve, or one the receiver couldn't keep in play, is an **ace**. A serve that is out or in the net is a **service error**. An attack that wins the point is a **kill**. A blocker whose block ends the rally on the attacker's side gets a **block point**, and the attacker gets an **attack error**. An attack out or into the net is an **attack error**. Anything else lost on a touch is an **error** for the last toucher.
- **Player points** = kills + aces + block points.

## Known limitations (read before trusting the numbers)

1. **Camera height matters most.** From a low camera behind an endline the far team is small and hidden behind the near team; their touches are often missed. The far-court band, pose and whistle/next-serve logic mitigate this, but a camera ~3 m high helps more than any model.
2. **Ball detection** uses COCO's "sports ball"; a volleyball-specific model (`--ball-weights`, or TrackNet) is the biggest remaining accuracy win.
3. **Fixed camera per segment.** Re-calibrate after the camera moves (e.g. side change) and analyse segments separately, then `theia merge`.
4. **Jersey numbers** are read with PARSeq on the chest/back window and voted per slot; unreadable players stay `A-P3` until named in `roster.json`.
5. **Rallies whose end is not seen** get their winner from the next serve (the score is right) but no player credits, so stats can undercount.
6. **Thresholds** in `theia/settings.py` are first guesses; tune with `--settings` and re-run `analyze`.

## Next steps

- Volleyball ball detector (fine-tuned YOLO or TrackNetV3) and a person re-ID net (OSNet) instead of generic MobileNet features
- Rotation / service-order tracking to place hidden far-side players at serve time
- A review UI to correct rallies and touches, feeding labels back for training

## Tests

```bash
pytest   # rallies/stats, identity, smoothing, whistles, 3-D ball, calibration (all synthetic, ~1 s)
```

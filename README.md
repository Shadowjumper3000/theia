# theia — volleyball video analysis (first try)

Takes a volleyball video from a fixed camera and produces:

- **player tracking**: every player on court, with team and (when readable) jersey number
- **a bird's-eye video**: court map with players, the ball and landing spots, next to the annotated source video
- **a stats sheet** (`stats.xlsx` / `stats.csv`): points, kills, attacks, attack errors, hitting %, aces, serves, service errors, block points, block touches, digs, receptions, reception errors, sets, errors, per player plus team totals, and a rally-by-rally log with the running score

## Quick start

```bash
uv venv && uv pip install -e '.[dev]'

# 1. register the game (the video stays where it is)
theia game new 2026-09-27_club --video ~/Downloads/GX013416.MP4 --team-a Us --team-b Them

# 2. calibrate each camera position (or in the web UI: the "Court" button of a video)
theia calibrate 2026-09-27_club --name court1 --frame 5:00
theia calibrate 2026-09-27_club --name court2 --frame 15:00

# 3. split the video into sets: time ranges filmed from one calibrated position
theia set add 2026-09-27_club set1 --court court1 --end 8:27
theia set add 2026-09-27_club set2 --court court2 --start 8:55

# 4. process (all sets; --jobs 2 runs sets in parallel on a machine that can take it)
theia run 2026-09-27_club --device intel:cpu
theia game show 2026-09-27_club                  # which stages are done per set

# 5. optional: name players by hand, then re-analyse (seconds)
theia roster 2026-09-27_club set1                # look at output/<game>/set1_roster.png, fill input/<game>/set1_roster.json
theia analyze 2026-09-27_club set1

# 6. one stat sheet for the match
theia merge 2026-09-27_club                      # output/<game>/match_stats.xlsx
```

Try a short range first (`theia set add ... trial --court court1 --start 5:00 --end 6:00`).

## Layout

```
theia/  tests/          code
input/<game>/           what you create or edit
    game.json           video path, team names, sets (time range + calibration), setting overrides
    court1.json|png     one calibration per camera position (+ overlay to check it)
    set1_roster.json    hand-written player names for a set (optional)
output/<game>/          what you look at
    set1_birdseye.mp4   set1_stats.xlsx   set1_stats.csv   set1_rallies.csv   set1_touches.csv
    set1_roster.png     match_stats.xlsx  match_stats.csv  match_rallies.csv
work/<game>/<set>/      machine data (detections, tracks, pose, whistles, run.log); the slow part lives here
models/                 weights, OpenVINO exports, downloaded model caches
```

All four data folders are git-ignored. `THEIA_HOME` moves them. Sets share only the read-only
video and calibrations, so they can be processed in parallel (`theia run <game> --jobs N`).
Game-wide setting overrides go into `game.json` under `"settings"`; `--settings file.json` overrides per run.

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

### Learned actions from the ball alone (`theia actions`)

The fastest path to rallies and a score. It needs no calibration and no player detection,
only the VballNet ball pass (`theia candidates`, ~1 h per set on CPU):

```bash
theia candidates 2026-09-27_match              # ball pass + touch candidates per set
theia label 2026-09-27_match set3              # optional: hand-label touches (worth 3 sheet labels each)
theia actions 2026-09-27_match                 # output/<game>/<set>_ball_{rallies,touches,stats}.csv
theia actions 2026-09-27_match --holdout       # honest numbers: each set predicted by a model that never saw it
theia overlay 2026-09-27_match set3            # the rallies with ball, touches and sound; a score only where a scoresheet confirms it
theia clips 2026-09-27_match                   # clips and `theia reel` carry the same overlay; --no-overlay for plain cuts
```

- The model learned which team touched from one camera position. With a court calibration for the set's video, the
  side of the net decides instead: how large the ball looks says how far away it is, and a person behind a baseline
  names the server. This reads the video once around each touch (and runs the person detector a few times per rally);
  without a calibration nothing changes. If the camera was moved during a set, write the set's `court` in `game.json`
  as a list of `[from_second, calibration]`, for example `[[0, "court1"], [600, "court2"]]`.
- Rendered videos tag near-side players with the shirt number voted over their track ("wears this number", not
  "touched the ball"); stats never use the tags. The first render reads the video (slow), later ones use
  `work/<game>/<set>/tag_reads_*.csv`.
- Calibrate the court (in the browser or with `theia calibrate`) so shirt numbers are only read from people on or
  just around it, not from spectators or the bench. Without a calibration everybody large enough is read.
  `theia who` keeps a finished `*_ball_players.csv`; move it away to read again after calibrating.

- The ball pass uses a second network when you put it in `models/vballnet/`:
  `VballNetGridV3_seq9_grayscale_20260908_225156.onnx` from [vball-net](https://github.com/asigatchov/vball-net)
  (MIT). It is preferred wherever it sees the ball (held-out raised end view: ball recall 0.56 to 0.78, 18 frames;
  a side-on camera is untested). Without
  the file (or with `"ball_grid_model": null`) the pass runs as before.
- Every candidate is seen two ways: image crops around the ball (frozen MobileNet features)
  and the ball's trajectory over ±1 s. Each view gets ~62% of touch types; the two combined
  get ~66%.
- A rally grammar (serve > reception > set > attack > block/dig ...) decodes action **and**
  team together. That lifts team accuracy from 83% to 90%.
- A rally's winner is the team that serves next.
- Team A is the near side. If your team changes sides, give each set in `input/<game>/game.json`
  the times (seconds) it plays on the far side, e.g. `"far": [[510, 99999]]`; then A is your team
  in every output.
- Training data is every labelled set of the game: hand labels
  (`input/<game>/<set>_touch_labels.csv`) plus contact-sheet labels
  (`work/<game>/<set>/labelsheets/ai_labels*.csv`).
- Stats are per team (players need `detect`).

Measured on set 5 (first half, 14 rallies, model never saw it):

| | ball-only `actions` | 09-27 heuristic pipeline |
|---|---|---|
| rallies found / phantom | 14/14, 0 | 31 detected |
| serving team / winner right | 14/14, 14/14 | – |
| score | A6–B8 (exact) | A8–B22 |
| touches: right action + team | 63% aligned per rally (41% within ±0.5 s) | 15% |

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
- **Credits**: a serve the receiver couldn't keep in play, or one seen landing untouched in court, is an **ace**. A serve seen going out or into the net is a **service error**. A point where only the serve was detected and the ball was not seen landing is **unclear**: neither, because later touches are often missed. An attack that wins the point is a **kill**. A blocker whose block ends the rally on the attacker's side gets a **block point**, and the attacker gets an **attack error**. An attack out or into the net is an **attack error**. Anything else lost on a touch is an **error** for the last toucher.
- **Player points** = kills + aces + block points.

## Recording for better results

What the current footage (GoPro, ~2.3 m high, behind one endline) limits, measured on set 5:

- **Far team:** 23% of their touches produce no ball candidate (near team: 11%), and 13% get
  the wrong team. Far serves fly straight at the camera, so they barely change direction in
  the image.
- **Depth at the net:** attack and block (often <0.2 s apart) blur into one candidate.
  Attack vs set is the largest confusion, because from behind the endline the ball's height
  and depth are ambiguous.
- **Players:** the near server is out of frame, far jersey numbers are unreadable, and
  player detection costs ~5 h per set on CPU.

In order of value:

1. **Raise the camera to 4–6 m** (extension tripod, gallery or balcony), still centred
   behind an endline, and frame the area behind the far endline *and* the near server.
   This cuts occlusion of the far team, the main error source.
2. **A second camera behind the other endline.** Each team is then the "near" team in one
   view, where recall is 89–95% instead of 77–80%. You also get jersey numbers on backs
   and triangulated 3-D ball heights (set vs attack vs free ball, in/out). Sync the two
   from the audio (the whistle detector already exists). Alternative: one elevated
   side-on camera at the net line (net crossings and blocks become lateral motion, team is
   left/right). But side-on hides numbers and squeezes the far sideline.
3. **Camera settings:** 1080p **60 fps** (an attack→block is 3 frames at 30 fps), fast
   shutter if available (sharper ball), **Linear lens** (no fisheye), **stabilisation off**
   (it moves the frame and breaks the calibration), audio on.
4. **Keep the camera still within a video**, and note when it moves (side change), so each
   piece needs one calibration.
5. **Write down the set scores**, or photograph the scoresheet: free ground truth for every
   set. **Hand-label one more set** (`theia label`, a few hundred touches): measured +6 pts
   touch-type accuracy from ~200 labels, more than any model change tried.
6. **A GPU** (or a cloud box for `detect`) makes player-level stats practical on every set.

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

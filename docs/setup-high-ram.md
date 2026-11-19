# Moving theia to a high-RAM machine: task list

State on atlas (7.6 GB RAM, CPU only, 2026-11-19): everything runs, but one video per process, and
the slow stages took hours. `input/`, `work/`, `output/`, `data/`, `models/` are git-ignored, so the
repo alone is not enough; step 3 lists what to copy.

## 1. Machine
- [ ] 16 GB RAM or more (8 GB runs one stage at a time), 8+ CPU cores; a CUDA GPU is optional but cuts
      ball detection (~15 h on atlas) and `who` (~1.5 h) to minutes.
- [ ] Python 3.11+, ffmpeg and ffprobe on PATH, ~40 GB free disk (videos are 35 GB).

## 2. Code
- [ ] `git clone` the repo (branch main), `uv venv && uv pip install -e .`
- [ ] Extra packages used by the new code if not pulled in by pyproject: `nltk` (PARSeq needs it), `easyocr`,
      `ultralytics`, `onnxruntime`, `timm`, `scikit-learn`, `fastapi`, `uvicorn`.
- [ ] GPU box: install the CUDA build of torch and onnxruntime-gpu, then pass the device (`--device cuda:0`
      exists on `detect`; `theia/who.py` currently uses the default device, one line to change).
- [ ] `python -m pytest -q tests` (42 should pass).

## 3. Data to copy from atlas (`/work/theia`, git-ignored)
- [ ] `input/web/game.json` (matches, set results, source URLs) and `input/web/training_5_touch_labels.csv`
- [ ] `input/2026-09-27_match/` (labelled donor game used for training)
- [ ] `work/web/*/` : `candidates.csv`, `features.pkl`, `balls_vballnet.csv`, `meta.json`, `whistles.csv`
      (1.1 GB; saves ~15 h of ball detection). Also `work/web/downloads.jsonl`, `work/music_analysis.json`
- [ ] `output/web/` (rallies, touches, clips, reel; 143 MB, regenerable)
- [ ] Videos: re-download from the album https://photos.app.goo.gl/RWUYvejCFsmEYP6b8 (6 items, sizes in
      `downloads.jsonl`) or copy `data/uploads/` (35 GB). Keep the same paths, or edit `video` in game.json.
- [ ] Models into `models/`: `yolo11s.pt`, `torch/` (PARSeq cache, MobileNetV3), `vballnet/`. All are
      re-downloadable (YOLO11 assets release, `baudm/parseq` via torch hub).
- [ ] Music: `data/music/hype/` holds symlinks to files on atlas `/volume3/music`; copy real hype-labelled
      songs and set `THEIA_MUSIC`.
- [ ] Set `THEIA_HOME` to the new project dir (paths resolve from it).

## 4. Finish the interrupted run
- [ ] `theia who web game_1 ... game_5` (one set per process; or all at once with enough RAM). Skipped
      sets that already have `output/web/<set>_ball_players.csv`. None finished on atlas.
- [ ] `theia web --host 0.0.0.0 --port 8000`; open Analytics: the by-number table appears.

## 5. Open problems (the real work)
- [ ] Rally winner is wrong: the analysis has DUWO07 winning all 5 sets, actual 3:2 (games 2 and 3 went to
      WSV). Counted points are far below real set scores (a set needs 25+). Likely missed far-side serves.
      Needs the real set scores or hand-checked rallies to tune `actions`/rally grammar in `theia/actions.py`.
- [ ] Re-generate reel and clips after that (`theia reel`, `theia clips`); they use team A's points.
- [ ] Number reading yield was 32% on a 40-touch test (small players). Options: track players across a rally
      and propagate reads, read at higher resolution, run `detect` with court calibration for the full
      identity pipeline (`theia/identity.py`).
- [ ] Add the user's own trained model (not found on atlas): get the file, check what it detects, compare it
      with VballNet and the pretrained models on short slices of game_2.
- [ ] Optional: more labelling in the web GUI (Label / train) improves the touch classifier.
- [ ] Check licences before sharing: YOLO11 is AGPL-3.0.

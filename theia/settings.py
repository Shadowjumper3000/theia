"""Tunable thresholds. Defaults are first guesses; override with --settings file.json."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class Settings:
    # --- detection (stage 1) ---
    weights: str = "yolo11s.pt"  # yolo11m.pt is ~2.5x slower, slightly better on the ball
    imgsz: int = 1920  # native 1080p width: far players under 90 px need it (found 57% at 1280, 87% at 1920)
    person_conf: float = 0.3
    ball_conf: float = 0.05  # keep weak ball candidates; the tracker gates them
    ocr_every_s: float = 1.0  # re-read each player's number at most this often
    ocr_max_per_frame: int = 2
    ocr_min_box_h: int = 100  # px; smaller (far-side) players are unreadable anyway
    idle_stride: int = 5  # between rallies only look at every Nth frame (1 = never skip)
    idle_after_s: float = 4.0  # ball still/unseen this long -> back to sampling
    ball_motion_frac: float = 0.006  # ball moving this fast (frame heights per frame) = play
    far_band: bool = True  # second, upscaled detection pass over the far half (small players/ball); needs --court
    far_band_scale: float = 2.0
    reid_every: int = 5  # frames between appearance samples per track
    reid_min_box_h: int = 40  # px
    ocr_backend: str = "parseq"  # parseq | easyocr

    # --- players ---
    min_track_s: float = 1.0
    court_margin_m: float = 3.0  # people whose median position is further out are not players
    stationary_std_m: float = 0.3  # line judges / referees barely move
    stitch_max_gap_s: float = 2.0  # re-join track fragments separated by at most this
    stitch_radius_m: float = 1.0
    stitch_speed_mps: float = 4.0  # plus this much distance per second of gap
    slot_number_min_share: float = 0.5  # numbers stage: winning number's share of all reads for a slot
    slot_number_min_votes: float = 1.0  # ... and its summed confidence
    ocr_min_votes: int = 2
    ocr_min_share: float = 0.5

    # --- identity (offline roster slots) ---
    max_players_per_team: int = 6  # on court at once
    max_slots_per_team: int = 9  # 6 + libero + substitutes over a segment
    min_tracklet_s: float = 0.3  # shorter fragments are noise
    handover_noise_m: float = 2.0  # position jump tolerated between consecutive fragments of one player
    id_link_threshold: float = 0.45  # max combined distance to join two tracklets as one player
    id_w_appearance: float = 1.0
    id_w_color: float = 0.5
    id_w_motion: float = 0.5  # penalty for implausible jumps between consecutive fragments
    spectator_inplay_frac: float = 0.5  # share of time inside court + free zone needed to be a player
    player_incourt_frac: float = 0.3  # share of time inside the court lines (bench / coaches never are)
    seated_aspect: float = 1.6  # box height/width below this looks seated (spectators)
    side_confidence: float = 0.8  # share of frames on one side of the net to trust side over jersey colour

    person_height_m: float = 1.85  # volleyball players are tall; used to place players whose feet are hidden
    hidden_feet_ratio: float = 0.8  # box shorter than this share of a standing person + bottom covered = feet hidden
    play_area_margin_m: float = 4.0  # player positions further off court than this are measurement errors

    # --- smoothing ---
    smooth_accel_mps2: float = 4.0  # process noise (random acceleration)
    smooth_max_gap_s: float = 3.0  # bridge missing detections up to this long
    max_speed_mps: float = 8.0
    jump_rise_frac: float = 0.08  # feet this far (fraction of box height) above their recent low point = airborne
    foot_sigma_u: float = 0.05  # measurement noise of the foot point, fraction of box width
    foot_sigma_v: float = 0.03  # ... fraction of box height

    # --- audio ---
    whistle_band_lo_hz: float = 1800.0
    whistle_band_hi_hz: float = 5000.0
    whistle_min_db: float = 18.0  # tonal peak above the band median
    whistle_min_s: float = 0.15
    whistle_max_s: float = 3.0

    # --- ball 3-D ---
    flight_min_points: int = 6
    flight_max_rms_px: float = 6.0
    contact_height_m: float = 2.0  # typical height of the ball at a touch (prior)
    net_height_m: float = 2.43  # men 2.43, women 2.24

    # --- pose ---
    pose_weights: str = "yolo11n-pose.pt"
    pose_imgsz: int = 1280
    pose_window_s: float = 0.3  # run pose this long around each candidate contact

    # --- ball ---
    ball_fps: float = 10.0  # frames per second the ball network looks at; positions between are interpolated
    # second ball network, every frame, preferred where it sees the ball (file under models/; skipped if absent)
    ball_grid_model: str | None = "vballnet/VballNetGridV3_seq9_grayscale_20260908_225156.onnx"
    ball_acquire_conf: float = 0.25
    ball_gate: float = 0.08  # max jump from prediction, fraction of frame height per frame
    ball_max_gap_s: float = 0.3  # interpolate across gaps up to this long
    static_window_s: float = 10.0  # a "ball" at the same spot this often is a floor mark / light
    static_cell_frac: float = 0.015  # spot size, fraction of frame height
    static_min_share: float = 0.2  # of the frames in the window that have any ball candidate

    # --- contacts ---
    contact_window_s: float = 0.1  # velocity is compared over +-window around a candidate
    contact_dv: float = 0.25  # min velocity change, in frame heights per second
    contact_min_angle_deg: float = 20.0
    contact_min_sep_s: float = 0.25
    candidate_dv: float = 0.15  # `theia candidates` bar: +4 pts of true touches covered, +25% candidates
    reach_above_head: float = 0.6  # expand player box upward by this fraction of its height
    reach_side: float = 0.25

    floor_margin_m: float = 4.0  # floor contacts further off court than this are discarded

    # --- rally logic ---
    w_serve_flight: float = 1.3  # evidence weights for who served / who won (log-odds-ish)
    w_serve_first_move: float = 0.8
    w_server_seen: float = 0.3
    w_landing: float = 0.8
    rally_windows: str = "whistle"  # whistle | activity
    ball_fast_frac: float = 0.008  # frame heights per frame: a served / attacked ball, not a toss back
    whistle_veto_s: float = 1.5  # fast flight this close before and after a whistle = play went on
    rally_join_gap_s: float = 3.5  # ball activity closer than this belongs to one rally
    min_dead_s: float = 6.0  # a new rally can't start sooner after the previous one ends
    whistle_lead_s: float = 9.0  # a rally needs a whistle at most this long before its first activity
    min_rally_contacts: int = 2
    min_rally_s: float = 1.5
    ball_active_frac: float = 0.004  # ball moving this fast (frame heights per frame) = play
    serve_pass_s: float = 1.0  # teammate touch within this after the "serve" = it was a pass, not a serve
    same_player_merge_s: float = 1.5  # toss + serve by the same player collapse to one touch
    rally_gap_s: float = 2.0  # ball unseen this long ends the rally
    server_behind_m: float = 0.2  # at a serve whistle the server stands at least this far behind the endline
    serve_zone_m: float = 1.0  # server must be within this distance inside the endline (or behind it)
    block_zone_m: float = 1.5  # touch this close to the net right after an opponent's attack is a block
    bounce_radius_m: float = 2.5  # server bouncing the ball before serving
    line_tolerance_m: float = 0.05
    # --- learned actions (`theia actions`, ball-only) ---
    action_touch_threshold: float = 0.5  # classifier P(touch) to keep a candidate
    action_prior_strength: float = 0.25  # 0 = classifier as trained (over-calls touches), 1 = fully re-weighted to the candidates' mix (misses most real touches)
    action_touch_lo: float | None = None  # lower bar for a candidate next to a kept touch (hysteresis); None = off
    action_hys_s: float = 3.0
    action_serve_thr: float | None = 0.4  # P(serve) that keeps a candidate regardless of P(touch); None = off
    action_rally_gap_s: float = 3.5  # kept touches further apart than this start a new rally

    @classmethod
    def load(cls, path: str | Path | None) -> "Settings":
        if not path:
            return cls()
        data = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)

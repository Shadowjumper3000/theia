# Plan: scoresheet, player database, sharing, docker

Status: built (see docs/deploy.md for the steps on the Docker host). Differences from the plan: no email; an admin creates people and sends a one-time login link; share links are shown once. Decisions needed from David are at the end.

## 1. Scoresheet per match
Upload (PNG/JPG/PDF photo or scan) on a match, next to the videos.
1. Storage: `data/uploads/scoresheets/<match>/<file>`; row in the DB (section 3).
2. Reading: no reliable pretrained model for handwritten volleyball sheets. Two-step: (a) OCR draft with a pretrained
   reader (PARSeq for digits already installed; add a page-layout step), (b) a correction form in the web UI where the
   draft is shown next to the image and confirmed by hand. Confirmed data is the truth; OCR is only a head start.
3. Data model per set: final score, point-by-point running score (the sheet's serve order and point sequence), roster
   per team (number, name, libero flag), rotation line-ups, subs, timeouts.
4. Comparison with analysis, per rally: sheet point N (who scored, running score, who served) vs detected rally N
   (winner, serving team). Align by sequence (edit-distance on the winner string), not by index, so a missed or
   extra rally does not shift everything. Output per rally: match / mismatch / missing / extra, shown in the rally list.
5. Score as ground truth: with real set results, the winner inference (next-serve rule) can be tuned and the far-team
   under-detection measured. Rallies matched to the sheet become labelled data for the touch/team models.
6. Numbers: the sheet's roster for that match restricts jersey-number reads to numbers that exist
   (a read of 17 on a team with {3,7,9,12} is snapped or discarded). Likely lifts the 34% read yield.

## 2. Player database (across matches)
- `player(id, name, team, active)`, `roster_entry(match, player, number, role)`, so a number is only meaningful
  within a match (people change numbers).
- Seeded from each confirmed scoresheet; same name = same player, unknown names offered as "new or existing?".
- Stats keyed by player id, not number: touches, kills, aces, errors, serve %, per match and over time (Analytics gets
  a Players view and a season trend).
- Storage: SQLite file in a docker volume now (single writer, fine at this scale), schema through migrations
  (alembic). Move to Postgres only if more than one server process is needed.

## 3. Accounts and access
- Roles: admin (David), coach (sees whole team), player (sees own results and shared items).
- Player claims a profile through an invite link from the admin; login by magic link (email) or passkey. No password
  storage. Session cookie: HttpOnly, Secure, SameSite=Lax; CSRF token on writes.
- Every API route gets an auth dependency; today all routes are open on the Tailscale address.

## 4. Sharing
Share target: match, rally, clip, or "my hypest clips" (auto-collection per player).
1. A share = random 128-bit token, stored hashed (sha256), with target, creator, `expires_at`, `max_views`,
   `revoked_at`, optional passcode, scope (view / download). Default expiry 7 days, maximum 90.
2. Public page `/s/<token>` (no login) renders only the shared target; media served through signed URLs
   (HMAC over path + expiry, 10 min lifetime) so a copied media URL does not outlive the share.
3. Revocation is immediate (checked on every request); admin sees all shares and their view counts.
4. Rate limit per IP on `/s/*` and token guesses; constant-time compare; `noindex` header and
   `Referrer-Policy: no-referrer`.
5. Download of a clip: re-encoded 720p MP4 with a small "DUWO08 vs WSV, date" caption; rally and match shares stream
   only (no raw original file).
6. Player view: "My results" (per match number, points, errors, serves) and "My hypest clips" (top clips where that
   player touched the ball; needs jersey attribution, so quality depends on number reading plus the scoresheet roster).
   Hype score per clip is the one already used by the reel.
7. Share button on the match, rally, clip and player pages: pick expiry, passcode, copy link, share sheet on mobile.

## 5. Docker and network (decided: one monolith container)
One image, one container `theia`: web UI, API and the jobs it spawns as subprocesses (already how it works).
No caddy, no worker, no redis for now. `Dockerfile` and `docker-compose.yml` are in the repo root; state is the
project folder mounted at `/data`. The port binds to 127.0.0.1 by default, `THEIA_BIND=<tailscale ip>` exposes it
on the tailnet. TLS and public exposure (tunnel, section 4's public `/s/*` only) come later in front of it.
Split into proxy and worker only when public traffic or concurrent jobs need it. Backups: nightly copy of the
database and scoresheets. Run as non-root, healthcheck on `/api/matches`, memory limit 6 GB.

## 6. Build order
1. Docker and compose for the current app, auth on all routes, SQLite and migrations (no new features, safe base).
2. Scoresheet upload, correction form, per-rally comparison, winner-rule tuning against the sheets.
3. Player database, roster-constrained number reading, Players view.
4. Shares: tokens, expiry, signed media, public page, share buttons, admin list.
5. Player accounts, "My results", "My hypest clips".
6. Exposure (tunnel), backups, a security pass against `Code/security-guidelines.md`, load check of the media paths.
Each step is shippable on its own and gets tests (auth, expiry, revocation, comparison alignment).

## 7. Risks
- Handwritten sheets: OCR will be partly wrong; the correction form is not optional.
- Sharing video of identifiable players: GDPR consent from the team (names, faces); share expiry and delete-on-request.
- Number and attribution quality limits the player clips until the far-team and read-yield problems are fixed.
- 7.6 GB RAM on atlas: the worker must stay one job at a time.

# Deploy behind Nginx Proxy Manager (theia.davidhoerz.com)

Done in the repo: login, scoresheets, players, shares, single-container Docker. Left for the host with Docker:

1. `git pull`, copy `input/ work/ output/ data/ models/` next to the compose file (they are git-ignored), `docker compose build`.
2. NPM network: `docker network ls` to find it, set `NPM_NETWORK=<name>` (default `npm`) in `.env`, `docker compose up -d`.
3. NPM proxy host: domain `theia.davidhoerz.com`, forward `theia` port `8000` (http), Websockets off, request a Let's Encrypt cert, force SSL.
   Under "Advanced" add: `client_max_body_size 0; proxy_read_timeout 3600s; proxy_send_timeout 3600s; proxy_request_buffering off;`
   (video uploads are big and streamed). NPM sets `X-Forwarded-For/Proto`, which the app trusts for rate limits and the Secure cookie.
4. First start prints and saves the admin login link to `data/admin_login.txt` (valid 24 h, one use). Open it, then under Shares create
   people (coach, player linked to a player) and send each their one-time link.
5. Optional: limit `/` and `/api/*` (not `/s/*`, `/api/s/*`, `/login`, `/l/*`, `/healthz`) to the tailnet in NPM's access list. The app
   already requires a login for them.
6. Back up `data/theia.db` and `data/scoresheets/` nightly (labels in `input/web/` too); videos can be downloaded again.

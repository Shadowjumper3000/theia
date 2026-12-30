import re
import time

import pytest
from fastapi.testclient import TestClient

from theia import db
from theia.sheet import align, clean


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("THEIA_HOME", str(tmp_path))
    from theia import auth, web

    auth.bootstrap()
    c = TestClient(web.app, follow_redirects=False)
    tok = (tmp_path / "data" / "admin_login.txt").read_text().strip().rsplit("/", 1)[1]
    assert c.get(f"/l/{tok}").status_code == 303  # admin session cookie set
    c.headers["X-Theia"] = "1"
    return c, tok


def test_everything_needs_a_session_and_a_link_works_once(client, tmp_path):
    c, tok = client
    anon = TestClient(c.app, follow_redirects=False)
    assert anon.get("/api/matches").status_code == 401
    assert anon.get("/").status_code in (303, 307)
    assert anon.get(f"/l/{tok}").status_code == 410  # used already
    assert anon.get("/healthz").status_code == 200
    assert c.get("/api/me").json()["role"] == "admin"
    assert c.post("/api/logout", headers={"X-Theia": ""}).status_code == 403  # writes need the CSRF header


def test_player_sees_only_own_things(client):
    c, _ = client
    pid = c.post("/api/players", json={"name": "Anna"}).json()["id"]
    url = c.post("/api/users", json={"name": "Anna", "role": "player", "player_id": pid}).json()["login_url"]
    p = TestClient(c.app, follow_redirects=False, headers={"X-Theia": "1"})
    assert p.get("/l/" + url.rsplit("/", 1)[1]).status_code == 303
    assert p.get("/api/matches").status_code == 403
    assert p.get("/api/users").status_code == 403
    assert p.get("/api/me/results").json()["name"] == "Anna"
    assert p.post("/api/shares", json={"kind": "match", "match": "x"}).status_code == 403
    assert p.post("/api/shares", json={"kind": "player"}).status_code == 200  # own results


def test_share_expiry_views_passcode_revoke(client):
    c, _ = client
    pid = c.post("/api/players", json={"name": "Bo"}).json()["id"]
    pub = TestClient(c.app, follow_redirects=False)
    mk = lambda **k: c.post("/api/shares", json={"kind": "player", "player_id": pid, **k}).json()["url"].rsplit("/", 1)[1]
    t = mk(max_views=2)
    assert pub.get(f"/s/{t}").status_code == 200
    assert pub.get(f"/api/s/{t}").json()["title"] == "Bo"
    pub.get(f"/api/s/{t}")
    assert pub.get(f"/api/s/{t}").status_code == 410  # view limit
    t = mk()
    with db.conn() as d:
        d.execute("update shares set expires_at=?", (time.time() - 1,))
    assert pub.get(f"/api/s/{t}").status_code == 410  # expired
    t = mk(passcode="s3cret")
    assert pub.get(f"/api/s/{t}").json() == {"locked": True}
    assert pub.post(f"/api/s/{t}/unlock", json={"code": "no"}).status_code == 403
    assert pub.post(f"/api/s/{t}/unlock", json={"code": "s3cret"}).status_code == 200
    assert pub.get(f"/api/s/{t}").json()["title"] == "Bo"
    t = mk()
    sid = [s for s in c.get("/api/shares").json()][0]["id"]
    c.delete(f"/api/shares/{sid}")
    assert pub.get(f"/api/s/{t}").status_code == 410  # revoked
    assert pub.get("/s/not-a-token").status_code == 410
    assert pub.get(f"/s/{t}/v/pclip/m/clip_01_rally1.mp4").status_code in (404, 410)


def test_scoresheet_alignment_and_validation():
    st = [x[0] for x in align("AABAB", "AAAB")]  # the video missed the 3rd point and counted one wrong
    assert st.count("match") >= 3 and "missing" in st or "mismatch" in st
    assert [x[0] for x in align("ABAB", "ABAB")] == ["match"] * 4
    assert ("extra", None, 2) in align("ABB", "ABAB") or any(x[0] == "extra" for x in align("ABB", "ABAB"))
    d, w = clean({"roster": {"A": [{"number": 7, "name": "Anna"}]}, "sets": [{"points": "AAB", "score_A": 3, "score_B": 0}]})
    assert d["roster"]["A"][0]["number"] == 7 and w and "2-1" in w[0]
    with pytest.raises(Exception):
        clean({"roster": {"A": [{"number": 7}, {"number": 7}]}})


def test_rally_fixes_change_winner_and_score(tmp_path, monkeypatch):
    import pandas as pd

    monkeypatch.setenv("THEIA_HOME", str(tmp_path))
    from theia import fixes

    R = pd.DataFrame({"rally": [1, 2, 3], "start_s": [10.2, 40.0, 70.4], "serving_team": list("ABA"), "winner": list("AAB")})
    fixes.save("s", 40.0, {"winner": "B"})
    fixes.save("s", 70.4, {"ignore": True})
    out = fixes.apply("s", R)
    assert list(out.winner) == ["A", "B", "B"] and list(out.ignore) == [False, False, True]
    assert (out.score_A.iloc[-1], out.score_B.iloc[-1]) == (1, 1)  # the ignored rally scores nothing
    fixes.save("s", 40.0, None)
    assert list(fixes.apply("s", R).winner) == ["A", "A", "B"]


def test_every_static_file_of_the_pages_is_served(client):
    c, _ = client
    anon = TestClient(c.app, follow_redirects=False)
    names = set(re.findall(r"/static/[\w.-]+", c.get("/").text))  # index.html, as the admin gets it
    assert "/static/review.js" in names
    for n in names:
        assert anon.get(n).status_code == 200, n
    assert anon.get("/static/index.html").status_code == 404  # only the listed names


def test_score_restarts_each_set_and_set_warning_sees_hand_fixes(client, tmp_path):
    import pandas as pd

    c, _ = client
    from theia import fixes, share, web

    g = web.game()
    out = tmp_path / "output" / web.GAME_ID
    out.mkdir(parents=True, exist_ok=True)
    for sid, n in (("s1", 25), ("s2", 27)):  # s2: two rallies too many until a person removes them
        video = tmp_path / f"{sid}.mp4"
        video.touch()
        g.add_set(sid, None, 0, None, video)
        web.assign_match(sid, "Us vs Them")
        (g.set(sid).work / "meta.json").write_text('{"fps": 30}')
        pd.DataFrame({"rally": range(1, n + 1), "start_s": [20.0 * i for i in range(n)], "end_s": [20.0 * i + 5 for i in range(n)],
                      "serving_team": "A", "touches": 1, "sequence": "A serve", "end": "whistle", "winner": "A",
                      "score_A": range(1, n + 1), "score_B": 0}
                     ).to_csv(out / f"{sid}_ball_rallies.csv", index=False)
    mid = next(iter(g.load()["matches"]))
    assert c.get("/api/matches").json()[0]["videos"][1]["after_end"] == 2
    for start_s in (0.0, 20.0):
        fixes.save("s2", start_s, {"ignore": True})
    rows = c.get(f"/api/matches/{mid}/rallies").json()
    assert [(r["score_A"], r["score_B"]) for r in rows if r["set"] == "s2"][:3] == [(0, 0), (0, 0), (1, 0)]
    shared = share.content({"kind": "match", "target": {"match": mid}})["rallies"]
    assert shared[24]["score"] == [25, 0] and shared[-1]["score"] == [25, 0]
    m = c.get("/api/matches").json()[0]
    assert [(v["score_A"], v["after_end"]) for v in m["videos"]] == [(25, 0), (25, 0)] and m["score_A"] == 50
    a = c.get(f"/api/matches/{mid}/analytics").json()
    first = a["set_starts"][0]  # rows of s2 without the two ignored ones
    assert first == 25 and a["lead"][first - 1:first + 2] == [25, 1, 2]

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

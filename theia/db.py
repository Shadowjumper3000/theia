"""SQLite store for what people enter or own: accounts, players, rosters, scoresheets, shares.
Analysis results stay in the csv/json files; this file is the part that must be backed up."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager

from .paths import home

SCHEMA = """
create table if not exists users(id integer primary key, name text not null, role text not null check(role in ('admin','coach','player')),
  player_id integer, created real not null);
create table if not exists login_links(hash text primary key, user_id integer not null, expires_at real not null, used_at real);
create table if not exists sessions(hash text primary key, user_id integer not null, expires_at real not null);
create table if not exists players(id integer primary key, name text not null unique collate nocase);
create table if not exists roster(match text not null, team text not null, number integer not null, player_id integer,
  name text, primary key(match, team, number));
create table if not exists scoresheets(match text primary key, file text, data text, updated real);
create table if not exists shares(id integer primary key, hash text unique not null, kind text not null, target text not null,
  label text, creator integer, created real not null, expires_at real not null, max_views integer, views integer not null default 0,
  revoked_at real, pass_hash text, pass_salt text);
"""


def path():
    p = home() / "data" / "theia.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


@contextmanager
def conn():
    c = sqlite3.connect(path(), timeout=10)
    c.row_factory = sqlite3.Row
    c.execute("pragma foreign_keys=on")
    c.executescript(SCHEMA)
    try:
        yield c
        c.commit()
    finally:
        c.close()

"""PostgreSQL (quan ly bang pgAdmin 4): nguoi dung (users) + su kien nhan dien/gap (events).
Ket noi qua bien moi truong DATABASE_URL, vi du: postgresql://postgres:MATKHAU@localhost:5432/phanloai
"""
import os
from contextlib import closing

import psycopg2
from psycopg2.extras import RealDictCursor
from werkzeug.security import check_password_hash, generate_password_hash

_ENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.exists(_ENV):                       # doc KEY=VALUE tu file .env (khong ghi de bien moi truong co san)
    for _l in open(_ENV, encoding="utf-8"):
        _k, _, _v = _l.strip().partition("=")
        if _k and not _k.startswith("#"):
            os.environ.setdefault(_k.strip(), _v.strip().strip('"'))

DSN = os.environ.get("DATABASE_URL", "postgresql://postgres@localhost:5432/phanloai")
ROLES = ("admin", "viewer")
# Tai khoan co dinh (viewer = "nguoi dung"). Admin con phai nhap ma gui ve email.
FIXED_USERS = (("duykhanh", "123456789", "admin"), ("nhom6", "123456789", "viewer"))
IntegrityError = psycopg2.IntegrityError
_COLS = ("id, to_char(ts,'YYYY-MM-DD HH24:MI:SS') AS ts, category, model_class, zone, conf, e, "
         'r AS "R", action, result')


def _run(sql, args=()):
    with closing(psycopg2.connect(DSN, connect_timeout=5)) as c:
        with c, c.cursor(cursor_factory=RealDictCursor) as cur:     # `with c` = commit / rollback
            cur.execute(sql, args)
            return cur.fetchall() if cur.description else []


def init():
    """Tao bang neu chua co (giong schema.sql). Database 'phanloai' phai tao san trong pgAdmin."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema.sql"), encoding="utf-8") as f:
        _run(f.read())
    for name, pw, role in FIXED_USERS:          # tai khoan co dinh: moi lan khoi dong dat lai dung mat khau nay
        _run("INSERT INTO users(username,pw_hash,role) VALUES(%s,%s,%s) "
             "ON CONFLICT (username) DO UPDATE SET pw_hash=EXCLUDED.pw_hash, role=EXCLUDED.role",
             (name, generate_password_hash(pw), role))


def add_user(username, password, role):
    _run("INSERT INTO users(username,pw_hash,role) VALUES(%s,%s,%s)",
         (username, generate_password_hash(password), role))


def check_login(username, password):
    """Tra ve role neu dung, nguoc lai None."""
    rows = _run("SELECT pw_hash, role FROM users WHERE username=%s", (username,))
    return rows[0]["role"] if rows and check_password_hash(rows[0]["pw_hash"], password) else None


def add_event(cat, cls, zone, conf, e, R, action):
    return _run("INSERT INTO events(category,model_class,zone,conf,e,r,action) "
                "VALUES(%s,%s,%s,%s,%s,%s,%s) RETURNING id", (cat, cls, zone, conf, e, R, action))[0]["id"]


def set_result(event_id, result):
    _run("UPDATE events SET result=%s WHERE id=%s", (result, event_id))


def list_events(limit=100, category=None, action=None, since=None, until=None):
    """since/until: 'YYYY-MM-DD' (until gom ca ngay cuoi)."""
    where, args = [], []
    for col, val in (("category", category), ("action", action)):
        if val:
            where.append(f"{col}=%s")
            args.append(val)
    if since:
        where.append("ts >= %s::date")
        args.append(since)
    if until:
        where.append("ts < %s::date + 1")
        args.append(until)
    sql = f"SELECT {_COLS} FROM events" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY id DESC LIMIT %s"
    return _run(sql, (*args, limit))


def stats(since=None, until=None):
    """Thong ke (co the loc theo ngay YYYY-MM-DD, until gom ca ngay cuoi)."""
    conds, args = [], []
    if since:
        conds.append("ts >= %s::date")
        args.append(since)
    if until:
        conds.append("ts < %s::date + 1")
        args.append(until)

    def where(extra=None):
        c = conds + ([extra] if extra else [])
        return " WHERE " + " AND ".join(c) if c else ""

    DONE = "result='done'"
    many = lambda sql: _run(sql, args)
    one = lambda sql: _run(sql, args)[0]
    return {"by_category": many(f"SELECT category, COUNT(*)::int n FROM events{where()} GROUP BY category"),
            "by_action": many(f"SELECT action, COUNT(*)::int n FROM events{where()} GROUP BY action"),
            "by_day": many("SELECT * FROM (SELECT ts::date::text AS day, COUNT(*)::int n FROM events"
                           f"{where()} GROUP BY 1 ORDER BY 1 DESC LIMIT 14) t ORDER BY day"),
            "total": one(f"SELECT COUNT(*)::int n FROM events{where()}")["n"],
            "picked_done": one(f"SELECT COUNT(*)::int n FROM events{where(DONE)}")["n"],
            "avg_conf": one(f"SELECT ROUND(AVG(conf)::numeric,3)::float v FROM events{where()}")["v"],
            "avg_R": one(f"SELECT ROUND(AVG(r)::numeric,1)::float v FROM events{where()}")["v"]}

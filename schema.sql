-- Chạy trong pgAdmin 4: chuột phải database "phanloai" -> Query Tool -> dán file này -> F5.
-- (App cũng tự chạy file này khi khởi động; an toàn chạy nhiều lần.)
CREATE TABLE IF NOT EXISTS users (
    id       BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    pw_hash  TEXT NOT NULL,
    role     TEXT NOT NULL CHECK (role IN ('admin', 'viewer'))
);

CREATE TABLE IF NOT EXISTS events (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ts          TIMESTAMP NOT NULL DEFAULT now(),
    category    TEXT,
    model_class TEXT,
    zone        TEXT,
    conf        DOUBLE PRECISION,
    e           DOUBLE PRECISION,
    r           DOUBLE PRECISION,
    action      TEXT,
    result      TEXT
);

CREATE INDEX IF NOT EXISTS events_ts_idx ON events (ts DESC);

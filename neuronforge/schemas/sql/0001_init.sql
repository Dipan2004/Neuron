-- Index only. Every row is rebuildable from run directories; the server process is the sole writer.
CREATE TABLE runs (
  run_id TEXT PRIMARY KEY,
  path TEXT NOT NULL UNIQUE,
  name TEXT NOT NULL,
  created_at TEXT NOT NULL,
  spec_fingerprint TEXT NOT NULL,
  dataset_fingerprint TEXT NOT NULL,
  trust TEXT NOT NULL CHECK (trust IN ('local','imported')),
  state TEXT NOT NULL CHECK (state IN ('CREATED','STARTING','RUNNING','PAUSED','STOPPING','STOPPED','COMPLETED','FAILED','CRASHED','LOST')),
  attempt INTEGER NOT NULL DEFAULT 0,
  last_seq INTEGER NOT NULL DEFAULT 0,
  indexed_bytes INTEGER NOT NULL DEFAULT 0   -- events.jsonl offset already indexed
) STRICT;
CREATE TABLE metrics (
  run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
  seq INTEGER NOT NULL,
  step INTEGER NOT NULL,
  train_loss REAL, val_loss REAL, lr REAL, grad_norm REAL, tokens_per_s REAL,
  PRIMARY KEY (run_id, seq)
) STRICT, WITHOUT ROWID;
CREATE INDEX metrics_by_step ON metrics(run_id, step);
CREATE TABLE checkpoints (
  run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
  step INTEGER NOT NULL,
  path TEXT NOT NULL,
  manifest_sha256 TEXT NOT NULL,
  PRIMARY KEY (run_id, step)
) STRICT, WITHOUT ROWID;
-- Sparse seq -> byte offset map for replay from a cursor.
CREATE TABLE event_offsets (
  run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
  seq INTEGER NOT NULL,
  byte_offset INTEGER NOT NULL,
  PRIMARY KEY (run_id, seq)
) STRICT, WITHOUT ROWID;
PRAGMA user_version = 1;

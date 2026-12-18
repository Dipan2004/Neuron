"""ADR-0006: a worker outlives the process that started it. Runs on all three OSes in CI."""
import json
import subprocess
import sys
import time

CHILD = """
import json, os, sys, time
out = sys.argv[1]
for i in range(60):
    tmp = out + ".tmp"
    with open(tmp, "w") as f: json.dump({"pid": os.getpid(), "beat": i}, f)
    try: os.replace(tmp, out)
    except PermissionError: pass  # Windows: a reader has it open; skip this beat
    if os.path.exists(out + ".stop"): break
    time.sleep(0.1)
"""

PARENT = """
import subprocess, sys
args = [sys.executable, "-c", sys.argv[1], sys.argv[2]]
kw = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
if sys.platform == "win32":
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    try:
        subprocess.Popen(args, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB, **kw)
        print("detached")
    except PermissionError:
        subprocess.Popen(args, creationflags=flags, **kw)
        print("job_bound")
else:
    subprocess.Popen(args, start_new_session=True, **kw)
    print("detached")
"""


def read(path):
    for _ in range(100):
        try:
            return json.loads(path.read_text())
        except (FileNotFoundError, PermissionError, ValueError):
            time.sleep(0.05)
    raise AssertionError("no heartbeat")


def test_child_survives_parent_exit(tmp_path):
    hb = tmp_path / "heartbeat.json"
    parent = subprocess.run([sys.executable, "-c", PARENT, CHILD, str(hb)], capture_output=True, text=True, timeout=30)
    assert parent.returncode == 0, parent.stderr
    assert parent.stdout.strip() in ("detached", "job_bound")
    first = read(hb)["beat"]  # the parent has already exited here
    time.sleep(0.6)
    assert read(hb)["beat"] > first
    (tmp_path / "heartbeat.json.stop").touch()

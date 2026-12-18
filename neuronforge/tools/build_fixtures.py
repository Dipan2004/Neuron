"""Writes the ModelSpec, event-stream, checkpoint and document fixtures. Deterministic: rerun leaves no diff."""
import base64
import hashlib
import json
import random
import struct
import sys
from math import prod
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.reference.modelspec import fingerprint  # noqa: E402

FX = ROOT / "tests" / "fixtures"
TS = "2026-12-18T10:00:00Z"
ULID = "01JFBZ8Q6R5M7T9V1W3X5Y7Z{:02d}"


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else (json.dumps(data, indent=2) + "\n").encode())


def gpt(vocab, d, layers, heads, seq, *, norm="rmsnorm", bias=False, tie=True, seed=1337):
    """Hand-declared decoder-only GPT: pre-norm, learned positions, fused qkv."""
    ff, full = 4 * d, ["B", "T", d]
    params, nodes, edges = [], [], []

    def param(name, shape, group, role, aliases=()):
        params.append({"name": name, "shape": shape, "dtype": "fp32", "group": group, "trainable": True, "aliases": list(aliases), "init_role": role})

    def node(i, kind, typ, ins, out):
        nodes.append({"id": i, "kind": kind, "type": typ, "in": ins, "out": [out]})

    def normed(i):
        param(f"{i}.weight", [d], "norm", "norm_weight")
        if norm == "layernorm" and bias:
            param(f"{i}.bias", [d], "norm", "bias")
        node(i, "module", norm, [full], full)

    def linear(i, fan_in, fan_out, group, role):
        param(f"{i}.weight", [fan_out, fan_in], group, role)
        if bias:
            param(f"{i}.bias", [fan_out], group, "bias")

    param("tok_emb.weight", [vocab, d], "embedding", "embedding", ["lm_head.weight"] if tie else [])
    param("pos_emb.weight", [seq, d], "embedding", "embedding")
    node("tok_emb", "module", "embedding", [["B", "T"]], full)
    node("pos_emb", "module", "embedding", [["T"]], ["T", d])
    node("embed_add", "op", "add", [full, ["T", d]], full)
    edges += [["tok_emb", "embed_add"], ["pos_emb", "embed_add"]]
    prev = "embed_add"
    for n in range(layers):
        b = f"blocks.{n}"
        for ln, body, typ in (("ln1", "attn", "causal_self_attention"), ("ln2", "mlp", "mlp_gelu")):
            normed(f"{b}.{ln}")
            if body == "attn":
                linear(f"{b}.attn.qkv", d, 3 * d, "attention", "linear")
                linear(f"{b}.attn.proj", d, d, "attention", "linear_residual_out")
            else:
                linear(f"{b}.mlp.fc", d, ff, "mlp", "linear")
                linear(f"{b}.mlp.proj", ff, d, "mlp", "linear_residual_out")
            node(f"{b}.{body}", "module", typ, [full], full)
            add = f"{b}.{body}_add"
            node(add, "op", "add", [full, full], full)
            edges += [[prev, f"{b}.{ln}"], [f"{b}.{ln}", f"{b}.{body}"], [f"{b}.{body}", add], [prev, add]]
            prev = add
    normed("ln_f")
    node("lm_head", "module", "linear", [full], ["B", "T", vocab])
    edges += [[prev, "ln_f"], ["ln_f", "lm_head"]]
    if not tie:
        param("lm_head.weight", [vocab, d], "head", "linear")
    count = sum(prod(p["shape"]) for p in params)
    spec = {
        "schema_version": 1, "kind": "decoder_lm", "compiler": {"name": "neuronforge-fixture", "version": "0.0.0"},
        "config": {"vocab_size": vocab, "hidden_size": d, "num_layers": layers, "num_heads": heads, "sequence_length": seq, "ffn_multiplier": 4,
                   "activation": "gelu", "norm": {"type": norm, "eps": 1e-05, "elementwise_affine": True, "bias": norm == "layernorm" and bias},
                   "positional_encoding": "learned", "attention_impl": "sdpa", "bias": {"attention": bias, "mlp": bias, "lm_head": False},
                   "dropout": {"embedding": 0.0, "attention": 0.0, "residual": 0.0}, "tie_word_embeddings": tie, "seed": seed},
        "dims": {"vocab": vocab, "d_model": d, "n_layers": layers, "n_heads": heads, "head_dim": d // heads, "d_ff": ff, "seq_len": seq},
        "init": {"policy": "neuron_gpt_v1", "seed": seed}, "graph": {"nodes": nodes, "edges": edges}, "params": params, "buffers": [],
        "state_dict_keys": sorted([p["name"] for p in params] + [a for p in params for a in p["aliases"]]),
        "estimates": {"param_count": count, "weights_bytes_fp32": 4 * count, "adamw_state_bytes_fp32": 8 * count}}
    spec["fingerprint"] = fingerprint(spec)
    return spec


def safetensors(shapes):
    """All-zero fp32 tensors in safetensors layout."""
    header, at = {}, 0
    for name in sorted(shapes):
        size = 4 * prod(shapes[name])
        header[name] = {"dtype": "F32", "shape": shapes[name], "data_offsets": [at, at + size]}
        at += size
    head = json.dumps(header, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    return struct.pack("<Q", len(head)) + head + bytes(at)


def event(seq, typ, payload, attempt=1):
    e = {"v": 1, "run_id": "run_001", "attempt": attempt, "seq": seq, "ts": TS, "type": typ, "payload": payload}
    return json.dumps(e, separators=(",", ":")).encode() + b"\n"


def main():
    tiny = gpt(64, 16, 2, 2, 32)
    fp = tiny["fingerprint"]
    put(FX / "modelspec/tiny_tied_rmsnorm.json", tiny)
    put(FX / "modelspec/tiny_untied_layernorm_bias.json", gpt(64, 16, 1, 4, 32, norm="layernorm", bias=True, tie=False))
    put(FX / "modelspec/milestone_1m.json", gpt(2048, 144, 3, 4, 256))

    start = event(1, "run.started", {"spec_fingerprint": fp, "resumed_from_step": None})
    metrics = b"".join(event(s, "training.metrics", {"step": s * 10, "train_loss": 4.0, "lr": 0.0003}) for s in range(2, 10))
    clean = start + metrics + event(10, "run.completed", {"step": 100, "exit_code": 0, "final_checkpoint": None})
    lines = clean.splitlines(keepends=True)
    es = FX / "event-stream"
    put(es / "clean.jsonl", clean)
    put(es / "empty.jsonl", b"")
    put(es / "two_attempts_continuous_seq.jsonl", b"".join(lines[:5]) + event(6, "run.started", {"spec_fingerprint": fp, "resumed_from_step": 40}, 2)
        + b"".join(event(s, "training.metrics", {"step": s * 10, "train_loss": 3.0, "lr": 0.0003}, 2) for s in (7, 8)))
    put(es / "torn_partial_json.jsonl", clean + lines[1][:37])
    put(es / "torn_no_newline_but_valid_json.jsonl", clean + event(11, "training.metrics", {"step": 110, "train_loss": 1.0, "lr": 0.1})[:-1])
    put(es / "nul_padded_tail.jsonl", clean + bytes(64))
    put(es / "torn_then_nul.jsonl", clean + lines[1][:20] + bytes(32))
    put(es / "only_torn_first_line.jsonl", start[:15])
    put(es / "midfile_corruption.jsonl", b"".join(lines[:4]) + lines[4][:30] + b"\n" + b"".join(lines[5:]))
    put(es / "seq_gap.jsonl", b"".join(lines[:4] + lines[5:]))
    put(es / "seq_regression.jsonl", b"".join(lines[:5] + lines[3:]))

    ck = FX / "checkpoint/step_000100"
    shapes = {p["name"]: p["shape"] for p in tiny["params"]}
    names = sorted(shapes)
    rnd = random.Random(0)
    version, state, gauss = rnd.getstate()
    files = {
        "model.safetensors": safetensors(shapes),
        "optimizer.safetensors": safetensors({f"{n}/{s}": shapes[n] for n in names for s in ("exp_avg", "exp_avg_sq")}),
        "optimizer.json": {"v": 1, "type": "adamw", "groups": [{"params": names, "hyper": {"lr": 0.0003, "beta1": 0.9, "beta2": 0.95, "eps": 1e-08, "weight_decay": 0.1}}],
                           "param_steps": dict.fromkeys(names, 100), "slots": ["exp_avg", "exp_avg_sq"]},
        "scheduler.json": {"v": 1, "type": "constant", "config": {"lr": 0.0003}, "last_step": 100},
        "scaler.json": {"v": 1, "enabled": False, "scale": None, "growth_tracker": None},
        "rng.json": {"v": 1, "python": {"version": version, "state": list(state), "gauss_next": gauss},
                     "numpy": {"bit_generator": "PCG64", "state": "35399562948360463058890781895381311971", "inc": "87136372517582989555478159403783844777", "has_uint32": 0, "uinteger": 0},
                     "torch_cpu": base64.b64encode(bytes(16)).decode(), "torch_cuda": []},
        "dataloader.json": {"v": 1, "epoch": 0, "cursor": 800, "seed": 1337, "sequence_length": 32},
        "spec.json": tiny, "train_config.json": {"max_steps": 1000}}
    for name, body in files.items():
        put(ck / name, body)
    zero = "sha256:" + "0" * 64
    put(ck / "manifest.json", {
        "format_version": 1, "run_id": "run_001", "attempt": 1, "step": 100, "epoch": 0, "tokens_seen": 25600, "created_at": TS,
        "spec_fingerprint": fp, "train_config_fingerprint": zero, "dataset_fingerprint": zero,
        "environment": {"python": "3.13.18", "torch": "2.14.1", "platform": "linux", "machine": "x86_64", "device": "cpu", "dtype": "fp32", "num_threads": 1, "deterministic": True},
        "files": {n: {"sha256": hashlib.sha256((ck / n).read_bytes()).hexdigest(), "size": (ck / n).stat().st_size} for n in files}})

    cmd = {"v": 1, "cmd_id": ULID.format(1), "run_id": "run_001", "attempt": 1, "command": "pause", "issued_at": TS}
    hb = {"v": 1, "run_id": "run_001", "attempt": 1, "hostname": "lab", "pid": 4242, "process_start_time": 1797588000.25, "ts": TS, "last_seq": 10, "step": 100,
          "last_step_ts": TS, "state": "RUNNING", "detach": "detached"}
    meta = {"run_format": 1, "run_id": "run_001", "name": "tiny", "created_at": TS, "created_by": {"name": "neuronforge", "version": "0.0.0"}, "spec_fingerprint": fp,
            "train_config_fingerprint": zero, "dataset_fingerprint": zero, "trust": "local"}
    insp = {"v": 1, "kind": "request", "inspection_id": "insp_001", "run_id": "run_001", "checkpoint": {"mode": "fresh", "max_age_steps": 50}, "probe_id": zero,
            "capture": ["attention_probs"], "layers": [0], "heads": [0, 1], "max_tokens": 32}
    ev = lambda typ, payload, **kw: {"v": 1, "run_id": "run_001", "attempt": 1, "seq": 1, "ts": TS, "type": typ, "payload": payload, **kw}
    req = {"v": 1, "id": 1, "method": "compile", "params": {"config": {"vocab_size": 64}}}
    ackp = {"cmd_id": ULID.format(1), "ctl_seq": 1, "command": "pause", "result": "applied", "state_before": "RUNNING", "state_after": "PAUSED", "step": 100}
    stopped = {"step": 100, "exit_code": 0, "final_checkpoint": "checkpoints/step_000100", "cmd_id": ULID.format(1)}
    failed = {"step": 100, "exit_code": 30, "error_code": "E_CHECKPOINT_WRITE", "message": "no space left", "cmd_id": ULID.format(1)}
    without = lambda d, k: {a: b for a, b in d.items() if a != k}
    # schema ref -> (valid documents, invalid documents); every invalid one breaks exactly one rule
    docs = {
        "control-command": ({"pause": cmd, "stop": {**cmd, "command": "stop", "args": {"checkpoint": False}}, "checkpoint_now": {**cmd, "command": "checkpoint_now", "args": {"max_age_steps": 50}}},
                            {"unknown_command": {**cmd, "command": "kill"}, "missing_attempt": without(cmd, "attempt"), "bad_ulid": {**cmd, "cmd_id": "1"},
                             "args_on_pause": {**cmd, "args": {"checkpoint": True}}, "extra_member": {**cmd, "shell": "rm"}}),
        "heartbeat": ({"running": hb, "no_step_yet": {**hb, "last_step_ts": None, "state": "STARTING"}}, {"worker_cannot_claim_crashed": {**hb, "state": "CRASHED"}, "pid_zero": {**hb, "pid": 0}}),
        "run-meta": ({"local": meta, "resumable_parent": {**meta, "parent": {"run_id": "run_000", "checkpoint_step": 50}}},
                     {"future_format": {**meta, "run_format": 2}, "live_state_not_allowed": {**meta, "state": "RUNNING"}, "short_fingerprint": {**meta, "spec_fingerprint": "sha256:00"}}),
        "inspection": ({"fresh": insp, "latest": {**insp, "checkpoint": {"mode": "latest"}},
                        "result": {"v": 1, "kind": "result", "inspection_id": "insp_001", "status": "completed", "checkpoint_step": 100, "checkpoint_source": "existing", "files": ["attn.safetensors"]}},
                       {"fresh_without_age": {**insp, "checkpoint": {"mode": "fresh"}}, "nothing_captured": {**insp, "capture": []}, "negative_layer": {**insp, "layers": [-1]},
                        "path_escape": {"v": 1, "kind": "result", "inspection_id": "insp_001", "status": "completed", "checkpoint_step": 1, "checkpoint_source": "existing", "files": ["../../etc/passwd"]}}),
        "compile-rpc": ({"hello": {"v": 1, "id": 1, "method": "hello", "params": {}}, "compile": req, "ok": {"v": 1, "id": 1, "result": {"spec": tiny}},
                         "config_error": {"v": 1, "id": 1, "error": {"code": "E_CONFIG_INVALID", "message": "num_heads must divide hidden_size", "fields": [{"path": "num_heads", "message": "3 does not divide 256"}]}}},
                        {"result_and_error": {"v": 1, "id": 1, "result": {"bye": True}, "error": {"code": "E_INTERNAL", "message": "x"}}, "compile_without_config": {**req, "params": {}}, "neither": {"v": 1, "id": 1}}),
        "event": ({"metrics_nonfinite": ev("training.metrics", {"step": 1, "train_loss": None, "lr": 0.1, "nonfinite": True}), "ack": ev("control.ack", ackp),
                   "stopping": ev("run.stopping", {"step": 100, "cmd_id": ULID.format(1)}),
                   "stopped": ev("run.stopped", stopped), "stopped_by_signal": ev("run.stopped", {**stopped, "cmd_id": None}),
                   "completed": ev("control.completed", {"cmd_id": ULID.format(1), "outcome": "done"}),
                   "abandoned": ev("control.completed", {"cmd_id": ULID.format(1), "outcome": "abandoned", "reconciled": True, "reason": "worker_died"}),
                   "failed": ev("run.failed", {"step": 1, "exit_code": 20, "error_code": "E_TELEMETRY_WRITE", "message": "disk full", "cmd_id": None}),
                   "failed_by_command": ev("run.failed", failed),
                   "dropped": ev("telemetry.dropped", {"count": 3, "first_step": 10, "last_step": 30, "stream": "metrics"}),
                   "checkpoint": ev("checkpoint.saved", {"step": 100, "path": "checkpoints/step_000100", "manifest_sha256": "0" * 64, "reconciled": True})},
                  {"seq_zero": ev("training.metrics", {"step": 1, "train_loss": 1, "lr": 0.1}, seq=0), "unknown_metric": ev("training.metrics", {"step": 1, "train_loss": 1, "lr": 0.1, "iq": 9}),
                   "failed_with_exit_zero": ev("run.failed", {"step": 1, "exit_code": 0, "error_code": "E_X", "message": "x", "cmd_id": None}), "failed_without_cmd_id": ev("run.failed", without(failed, "cmd_id")), "ack_bad_result": ev("control.ack", {**ackp, "result": "maybe"}), "stopping_without_cmd_id": ev("run.stopping", {"step": 100}), "stopped_without_cmd_id": ev("run.stopped", without(stopped, "cmd_id")),
                   "ack_without_step": ev("control.ack", without(ackp, "step")),
                   "type_and_payload_disagree": ev("run.paused", ackp), "completed_bad_outcome": ev("control.completed", {"cmd_id": ULID.format(1), "outcome": "retry"}),
                   "absolute_path": ev("checkpoint.saved", {"step": 1, "path": "/etc/passwd", "manifest_sha256": "0" * 64}), "local_time": {**ev("run.paused", {"step": 1, "cmd_id": None}), "ts": "2026-12-18T15:30:00+05:30"},
                   "inspection_not_in_event_log": ev("inspection.completed", {"inspection_id": "insp_001", "checkpoint_step": 1})}),
        "ws-frame": ({"event": {"v": 1, "kind": "event", "event": ev("control.ack", ackp)}, "resync": {"v": 1, "kind": "resync", "reason": "client_too_slow", "last_seq": 10}},
                     {"bare_event": ev("control.ack", ackp), "resync_without_cursor": {"v": 1, "kind": "resync", "reason": "client_too_slow"}}),
        "modelspec": ({}, {"future_version": {**tiny, "schema_version": 2}, "no_params": {**tiny, "params": []}, "absolute_node_id": {**tiny, "graph": {"nodes": [{"id": "/x", "kind": "op", "type": "add", "in": [], "out": []}], "edges": []}}}),
    }
    for schema, (good, bad) in docs.items():
        put(FX / "documents" / f"{schema}.json", {"valid": good, "invalid": bad})
    print("params:", {f.stem: json.loads(f.read_text())["estimates"]["param_count"] for f in sorted((FX / "modelspec").glob("*.json"))})


if __name__ == "__main__":
    main()

"""ModelSpec rules JSON Schema cannot express. Returns a list of violations."""
import hashlib
from math import prod

import rfc8785

BYTES = {"fp32": 4, "fp16": 2, "bf16": 2, "int64": 8, "int32": 4, "uint8": 1, "bool": 1}


def fingerprint(doc):
    body = {k: v for k, v in doc.items() if k != "fingerprint"}
    return "sha256:" + hashlib.sha256(rfc8785.dumps(body)).hexdigest()


def violations(s):
    c, d, e, out = s["config"], s["dims"], s["estimates"], []

    def check(ok, code):
        if not ok:
            out.append(code)

    check(c["hidden_size"] % c["num_heads"] == 0, "heads_do_not_divide_hidden")
    check(c["norm"]["type"] != "rmsnorm" or not c["norm"]["bias"], "rmsnorm_has_no_bias")
    check(d == {"vocab": c["vocab_size"], "d_model": c["hidden_size"], "n_layers": c["num_layers"], "n_heads": c["num_heads"],
                "head_dim": c["hidden_size"] // c["num_heads"], "d_ff": c["hidden_size"] * c["ffn_multiplier"],
                "seq_len": c["sequence_length"]}, "dims_mismatch_config")
    check(s["init"]["seed"] == c["seed"], "seed_mismatch")
    ids = [n["id"] for n in s["graph"]["nodes"]]
    check(len(ids) == len(set(ids)), "duplicate_node")
    check(all(a in ids and b in ids for a, b in s["graph"]["edges"]), "dangling_edge")
    names = [p["name"] for p in s["params"]] + [a for p in s["params"] for a in p["aliases"]]
    check(len(names) == len(set(names)), "duplicate_param_name")
    modules = {n["id"] for n in s["graph"]["nodes"] if n["kind"] == "module"}
    check(all(any(n.startswith(m + ".") for m in modules) for n in names), "param_without_module")
    keys = names + [b["name"] for b in s["buffers"] if b["persistent"]]
    check(sorted(keys) == sorted(s["state_dict_keys"]), "state_dict_keys_mismatch")
    tied = any("lm_head.weight" in p["aliases"] for p in s["params"])
    check(tied == c["tie_word_embeddings"], "tie_mismatch")
    count = sum(prod(p["shape"]) for p in s["params"])
    check(e["param_count"] == count, "param_count_mismatch")
    check(e["weights_bytes_fp32"] == 4 * count and e["adamw_state_bytes_fp32"] == 8 * count, "bytes_mismatch")
    check(s["fingerprint"] == fingerprint(s), "fingerprint_mismatch")
    return out

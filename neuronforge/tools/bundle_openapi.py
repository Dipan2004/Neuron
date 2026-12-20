"""Writes schemas/openapi.bundled.json: openapi.yaml with every URN reference resolved into components/schemas."""
import json
import re
from pathlib import Path

import yaml

DIR = Path(__file__).resolve().parents[1] / "schemas"
URN = re.compile(r"urn:neuronforge:schema:([\w-]+):1(?:#/(.*))?")


def pascal(name):
    return "".join(w[:1].upper() + w[1:] for w in re.split(r"[-_]", name))


def bundle():
    loaded, parts = set(), {}

    def target(schema, pointer):
        load(schema)
        if not pointer:
            return f"#/components/schemas/{pascal(schema)}"
        _, name, *rest = pointer.split("/")  # internal references always start at $defs/<name>
        return "/".join([f"#/components/schemas/{pascal(schema)}{pascal(name)}", *rest])

    def rewrite(node, home):
        """home: the schema file this node came from, or None for openapi.yaml."""
        if isinstance(node, list):
            return [rewrite(n, home) for n in node]
        if not isinstance(node, dict):
            return node
        node = {k: rewrite(v, home) for k, v in node.items()}
        ref = node.get("$ref")
        if isinstance(ref, str):
            if m := URN.fullmatch(ref):
                node["$ref"] = target(m[1], m[2])
            elif home:
                node["$ref"] = target(home, ref.removeprefix("#/"))
        return node

    def load(schema):
        if schema in loaded:
            return
        loaded.add(schema)
        doc = json.loads((DIR / f"{schema}.v1.json").read_text("utf-8"))
        defs = doc.pop("$defs", {})
        root = {k: v for k, v in doc.items() if k not in ("$schema", "$id")}
        if root.keys() - {"title", "description"}:  # common and checkpoint-state are only containers
            parts[pascal(schema)] = rewrite(root, schema)
        for name, body in defs.items():
            parts[pascal(schema) + pascal(name)] = rewrite(body, schema)

    api = rewrite(yaml.safe_load((DIR / "openapi.yaml").read_text("utf-8")), None)
    own = api["components"]["schemas"]
    if clash := own.keys() & parts.keys():
        raise SystemExit(f"component name collision: {clash}")
    own.update(sorted(parts.items()))
    return api


def render():
    return (json.dumps(bundle(), indent=2) + "\n").encode()


if __name__ == "__main__":
    (DIR / "openapi.bundled.json").write_bytes(render())
    print("wrote schemas/openapi.bundled.json")

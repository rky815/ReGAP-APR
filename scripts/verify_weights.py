"""Verify bundled ReGAP weights, original metadata and configurations offline."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREE = "e9e86d8a7f97a881b296c8e5133ff21b5ccb39a9"
SEEDS = [20260331, 20260401, 20260402, 20260403, 20260404]


def checked_file(path, entry, name):
    data = path.read_bytes()
    if path.suffix == ".json":
        data = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != entry[f"{name}_sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    # The source archive used CRLF for metadata and LF for the configurations.
    upstream = data.replace(b"\n", b"\r\n") if name == "metadata" else data
    header = b"blob " + str(len(upstream)).encode() + b"\0"
    if hashlib.sha1(header + upstream).hexdigest() != entry["upstream_blobs"][name]:
        raise ValueError(f"Upstream blob mismatch for {path}")
    return data


def verify():
    manifest = json.loads((ROOT / "checkpoints/manifest.json").read_text(encoding="utf-8"))
    if manifest["source_tree"] != TREE or [r["seed"] for r in manifest["entries"]] != SEEDS:
        raise ValueError("Unexpected checkpoint source or seed list")
    for entry in manifest["entries"]:
        name = f"seed{entry['seed']}"
        directory = ROOT / "checkpoints" / name
        checked_file(directory / "best_model.pt", entry, "weights")
        metadata = json.loads(checked_file(directory / "metrics.json", entry, "metadata"))
        config = json.loads(checked_file(ROOT / "configs" / f"{name}.json", entry, "config"))
        if (config["seed"] != entry["seed"] or config["run_id"] != name or config["seq_len"] != 24
                or metadata["best_epoch"] != entry["best_epoch"]
                or any(metadata[k] != config[k] for k in ("graph_k", "graph_sigma_km", "propagation_mode"))
                or any(config[k] != v for k, v in metadata["alpha_cfg"].items())):
            raise ValueError(f"Inconsistent training configuration for {name}")
        print(f"{name}: {entry['run']}, epoch {entry['best_epoch']}, OK")
    print("Verified five checkpoints, five complete training metadata files and five configurations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        verify()
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))

"""Verify the offline release manifest. Run before loading the study data or models."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[1]
BINARY = {".pt", ".npz", ".gz"}


def main():
    seen = set()
    for row in (ROOT/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = row.split("  ", 1)
        p = ROOT / name
        if name in seen or not p.is_file() or p.is_symlink() or ROOT not in p.resolve().parents:
            raise ValueError(f"Missing, duplicate or unsafe file: {name}")
        seen.add(name)
        with p.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest and p.suffix not in BINARY:
            # Allow a Git checkout that translates LF line endings to CRLF.
            raw = p.read_bytes().replace(b"\r\n", b"\n")
            if p.name == "metrics.json":
                raw = raw.replace(b"\n", b"\r\n")
            actual = hashlib.sha256(raw).hexdigest()
        if actual != digest:
            raise ValueError(f"File checksum mismatch: {name}")
    if not {"data/observations.csv.gz", "frozen/main14.csv", "evaluate.py"} <= seen:
        raise ValueError("Incomplete manifest")
    print(f"PASS: verified {len(seen)} listed files. Extra local files are not checked.")


if __name__ == "__main__":
    main()

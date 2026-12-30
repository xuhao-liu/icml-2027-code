"""Check archived code and settings without loading data or running a simulator."""
from hashlib import sha256
from pathlib import Path

root = Path(__file__).resolve().parent / "icml_exec_rate" / "pilot31"
for name, subdir in [("HASHES.txt", "frozen1229"), ("HASHES2.txt", "frozen1229b"),
                     ("HASHES3.txt", ".")]:
    count = 0
    for row in (root / name).read_text().splitlines():
        digest, sep, relative = row.partition("  ")
        if not sep or len(digest) != 64:
            continue
        path = root / relative
        if path.suffix not in {".py", ".md", ".sh", ".c", ".json", ".txt"}:
            continue
        if relative == "q3c.txt":
            path = root / "q3c_frozen.txt"
        elif (root / subdir / relative).is_file():
            path = root / subdir / relative
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name} mismatch for {relative}")
        count += 1
    if not count:
        raise SystemExit(f"No files checked in {name}")
    print(f"{name} verified {count} files")

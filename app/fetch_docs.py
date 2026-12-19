"""Download the source PDFs listed in docs_manifest.json and check them against the recorded SHA-256.

  python -m app.fetch_docs --out data/raw

The PDFs are not stored in the git repository; this script fetches them from the publishers' links.
A hash mismatch only prints a warning: it means the publisher changed the file since the evaluation
answer keys were written, so evaluation numbers may no longer match the indexed text.
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0 (compatible; policy-assistant-build)"}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
        out.write(resp.read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="docs_manifest.json")
    ap.add_argument("--out", default="data/raw")
    a = ap.parse_args()

    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, info in manifest.items():
        dest = out / name
        try:
            if not (dest.exists() and sha256_of(dest) == info["sha256"]):
                print(f"downloading {name} ...")
                download(info["url"], dest)
            digest = sha256_of(dest)
            status = "OK (matches recorded hash)" if digest == info["sha256"] else "WARNING: file differs from the recorded version"
            print(f"{name}: {dest.stat().st_size} bytes, {status}")
        except Exception as e:  # noqa: BLE001
            print(f"{name}: FAILED ({type(e).__name__}: {e})")
            failed.append(name)
    if failed:
        sys.exit(f"Could not fetch: {', '.join(failed)}")


if __name__ == "__main__":
    main()
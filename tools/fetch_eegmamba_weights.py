"""Download and verify the released EEGMamba checkpoint (MIT)."""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/weighting666/EEGMamba/resolve/main/pretrained_EEGMamba.pth"
SHA256 = "b452bb29ecf1d6131ba82a50c6e13823ec1d660d9009d013e691d19b2916f4fe"
DEFAULT = Path("data/pretrained/eegmamba/pretrained_EEGMamba.pth")


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--force", action="store_true", help="replace an existing file")
    args = parser.parse_args()
    output = args.output
    if output.exists() and not args.force:
        actual = digest(output)
        status = "verified" if actual == SHA256 else "SHA-256 MISMATCH"
        print(f"{output}: {actual} ({status})")
        raise SystemExit(0 if actual == SHA256 else 1)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".download", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        urllib.request.urlretrieve(URL, temp)
        actual = digest(temp)
        if actual != SHA256:
            raise SystemExit(f"SHA-256 mismatch: expected {SHA256}, got {actual}")
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{output}: {SHA256} (downloaded and verified)")


if __name__ == "__main__":
    main()

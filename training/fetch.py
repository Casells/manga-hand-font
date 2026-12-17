"""Download the fonts of ``fonts.json`` from github.com/google/fonts, each checked by its git hash.

    python -m training.fetch training/fonts.json fonts

A file is fetched by the hash it had when the net was taught, so a font changed since then does not change the
letters. Files that are already there and right are skipped.
"""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

_BLOB = "https://api.github.com/repos/google/fonts/git/blobs/{}"
_RAW = "https://raw.githubusercontent.com/google/fonts/main/{}"


def git_hash(data: bytes) -> str:
    """What git calls a file with these bytes."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "manga-hand-font-training"})
    with urllib.request.urlopen(request, timeout=60) as answer:
        return answer.read()


def fetch(path: str, sha: str) -> bytes:
    """The file as it was: from the main branch when it has not changed, else by its hash."""
    data = _get(_RAW.format(path))
    if git_hash(data) == sha:
        return data
    data = base64.b64decode(json.loads(_get(_BLOB.format(sha)))["content"])
    if git_hash(data) != sha:
        raise ValueError(f"{path}: got another file than {sha}")
    return data


def main(listing: str, folder: str) -> None:
    target = Path(folder)
    target.mkdir(parents=True, exist_ok=True)
    rows = json.loads(Path(listing).read_text("utf-8"))
    for number, (_kind, _family, _category, path, _size, sha) in enumerate(rows, 1):
        file = target / path.replace("/", "__")
        if file.is_file() and git_hash(file.read_bytes()) == sha:
            continue
        file.write_bytes(fetch(path, sha))
        print(f"{number}/{len(rows)} {path}")
        time.sleep(0.2)


if __name__ == "__main__":
    main(*sys.argv[1:])

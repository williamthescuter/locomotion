"""Read original CSVs and losslessly compressed GitHub copies."""
import gzip
import hashlib
from pathlib import Path


def open_csv(path):
    """Return a text stream, preserving the CSV reader's newline handling."""
    path = Path(path)
    reader = gzip.open if path.suffix == ".gz" else open
    return reader(path, "rt", newline="", encoding="utf-8-sig")


def source_info(path):
    """Record the original uncompressed CSV byte count and SHA-256."""
    path = Path(path)
    reader = gzip.open if path.suffix == ".gz" else open
    digest = hashlib.sha256()
    size = 0
    with reader(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return dict(file=path.name, bytes=size, sha256=digest.hexdigest())

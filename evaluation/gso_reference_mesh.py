"""Fetch a pinned Google Scanned Objects mesh from Gazebo Fuel."""

import hashlib
from urllib.request import urlopen


def fetch_reference(path, url, digest):
    if path.exists():
        payload = path.read_bytes()
    else:
        with urlopen(url, timeout=90) as response:
            payload = response.read()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"Unexpected GSO reference mesh at {path}")
    if not path.exists():
        path.write_bytes(payload)

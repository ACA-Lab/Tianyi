"""Fetch a verified member from an HTTP-accessible ZIP."""

import hashlib
import zlib


def download_member(session, url, name, spec, output):
    start, length = spec["offset"], spec["length"]
    end = start + length - 1
    path = output / name
    if (
        path.exists()
        and hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"]
    ):
        return path
    with session.get(
        url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=90
    ) as response:
        response.raise_for_status()
        if (
            response.status_code != 206
            or response.headers["Content-Range"].split("/")[0] != f"bytes {start}-{end}"
        ):
            raise OSError(
                f"The ZIP server did not return the selected bytes for {name}"
            )
        data = (
            response.content
            if spec.get("stored")
            else zlib.decompress(response.content, -zlib.MAX_WBITS)
        )
    if hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(f"Unexpected ZIP member content for {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path

"""Fetch a verified member from an HTTP-accessible ZIP."""

import bz2
import hashlib
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def member_chunks(session, url, start, length, range_size):
    for begin in range(start, start + length, range_size):
        end = min(begin + range_size, start + length) - 1
        separator = "&" if "?" in url else "?"
        part_url = f"{url}{separator}range_start={begin}"
        for attempt in range(4):
            try:
                with session.get(
                    part_url, headers={"Range": f"bytes={begin}-{end}"}, timeout=90
                ) as response:
                    response.raise_for_status()
                    if (
                        response.status_code != 206
                        or response.headers.get("Content-Range", "").split("/")[0]
                        != f"bytes {begin}-{end}"
                        or len(response.content) != end - begin + 1
                    ):
                        raise OSError(f"Incomplete ZIP range {begin}-{end}")
                    data = response.content
            except OSError:
                if attempt == 3:
                    raise
            else:
                yield data
                break


def download_member(session, url, name, spec, output, *, range_size=None):
    start, length = spec["offset"], spec["length"]
    end = start + length - 1
    path = output / name
    if path.exists() and file_hash(path) == spec["sha256"]:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    if range_size is not None:
        return write_member(
            member_chunks(session, url, start, length, range_size), spec, path
        )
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
        return write_member(response.iter_content(1024 * 1024), spec, path)


def write_member(chunks, spec, path):
    decoder = None
    if spec.get("compression") == "bzip2":
        decoder = bz2.BZ2Decompressor()
    elif not spec.get("stored"):
        decoder = zlib.decompressobj(-zlib.MAX_WBITS)
    digest = hashlib.sha256()
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with temporary.open("wb") as stream:
            for chunk in chunks:
                data = decoder.decompress(chunk) if decoder else chunk
                stream.write(data)
                digest.update(data)
        if digest.hexdigest() != spec["sha256"]:
            raise ValueError(f"Unexpected ZIP member content for {path.name}")
        temporary.replace(path)
    return path

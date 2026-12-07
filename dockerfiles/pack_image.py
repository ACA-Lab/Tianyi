"""Publish a flattened root filesystem as bounded OCI layers."""

import argparse
import gzip
import hashlib
import json
import posixpath
import subprocess
import tarfile
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

LAYER_BYTES = 2 * 1024**3
MANIFEST_TYPE = "application/vnd.oci.image.manifest.v1+json"
LAYER_TYPE = "application/vnd.oci.image.layer.v1.tar+gzip"
CONFIG_TYPE = "application/vnd.oci.image.config.v1+json"


class DigestWriter:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def write(self, data):
        self.digest.update(data)
        return self.stream.write(data)

    def flush(self):
        self.stream.flush()

    def checksum(self):
        return f"sha256:{self.digest.hexdigest()}"


def upload_blob(reference, blob, digest, media_type):
    size = blob.tell()
    blob.seek(0)
    subprocess.run(
        ["regctl", "blob", "put", reference, "--digest", digest],
        stdin=blob,
        check=True,
    )
    return {"mediaType": media_type, "digest": digest, "size": size}


def copy_image(source, reference):
    copy = ["regctl", "image", "copy", source, reference]
    for attempt in range(3):
        try:
            subprocess.run(copy, check=True)
        except subprocess.CalledProcessError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
        else:
            break


@contextmanager
def export_rootfs(image):
    layout = Path(tempfile.gettempdir()) / "tianyi-oci-cache"
    image_tag = hashlib.sha256(image.encode()).hexdigest()
    cached = f"ocidir://{layout}:{image_tag}"
    copy_image(image, cached)

    with (
        tempfile.TemporaryFile() as rootfs,
        subprocess.Popen(
            ["regctl", "image", "export", cached], stdout=subprocess.PIPE
        ) as export,
    ):
        subprocess.run(
            ["crane", "export", "-", "-"],
            stdin=export.stdout,
            stdout=rootfs,
            check=True,
        )
        if export.wait():
            raise subprocess.CalledProcessError(export.returncode, export.args)
        rootfs.seek(0)
        yield rootfs


def hardlink_groups(source):
    links = {
        posixpath.normpath(member.name): member for member in source if member.islnk()
    }
    groups = defaultdict(list)
    for path, member in links.items():
        target = posixpath.normpath(member.linkname)
        seen = {path}
        while target in links:
            if target in seen:
                raise ValueError(f"Hard-link cycle at {path}")
            seen.add(target)
            target = posixpath.normpath(links[target].linkname)
        groups[target].append(member)

    for target, members in groups.items():
        for member in members:
            member.linkname = target
            member.pax_headers.pop("linkpath", None)
    return groups


def pack_layers(source, reference, links, limit):
    members = iter(source)
    member = next(members, None)
    while member is not None:
        with tempfile.TemporaryFile() as blob:
            compressed = DigestWriter(blob)
            with gzip.GzipFile(
                filename="", fileobj=compressed, mode="wb", compresslevel=1, mtime=0
            ) as gzip_stream:
                uncompressed = DigestWriter(gzip_stream)
                with tarfile.open(
                    fileobj=uncompressed, mode="w|", format=tarfile.PAX_FORMAT
                ) as layer:
                    size = 0
                    while member is not None:
                        if member.islnk():
                            member = next(members, None)
                            continue
                        path = posixpath.normpath(member.name)
                        entry_size = 512 * (1 + len(links.get(path, ())))
                        entry_size += ((member.size + 511) // 512) * 512
                        if size and size + entry_size > limit:
                            break
                        if member.isfile():
                            with source.extractfile(member) as payload:
                                layer.addfile(member, payload)
                        else:
                            layer.addfile(member)
                        # OCI unpacking resolves hard links inside their own layer.
                        for link in links.pop(path, ()):
                            layer.addfile(link)
                        size += entry_size
                        member = next(members, None)
            descriptor = upload_blob(reference, blob, compressed.checksum(), LAYER_TYPE)
            yield descriptor, uncompressed.checksum()


def pack_rootfs(rootfs, config, reference, limit):
    with tarfile.open(fileobj=rootfs, mode="r:") as source:
        links = hardlink_groups(source)
    rootfs.seek(0)
    with tarfile.open(fileobj=rootfs, mode="r:") as source:
        packed = list(pack_layers(source, reference, links, limit))
    if not packed or links:
        raise ValueError(
            "The image root filesystem is empty or has unresolved hard links"
        )
    if len(packed) >= 128:
        raise ValueError("The packed image exceeds the Docker overlay2 layer limit")

    layers, diff_ids = zip(*packed, strict=True)
    config["rootfs"] = {"type": "layers", "diff_ids": diff_ids}
    config["history"] = [{"created_by": "Pack A100 runtime filesystem"} for _ in layers]
    encoded = json.dumps(config, separators=(",", ":")).encode()
    digest = f"sha256:{hashlib.sha256(encoded).hexdigest()}"
    with tempfile.TemporaryFile() as blob:
        blob.write(encoded)
        config_descriptor = upload_blob(reference, blob, digest, CONFIG_TYPE)

    manifest = {
        "schemaVersion": 2,
        "mediaType": MANIFEST_TYPE,
        "config": config_descriptor,
        "layers": layers,
    }
    subprocess.run(
        ["regctl", "manifest", "put", reference, "--content-type", MANIFEST_TYPE],
        input=json.dumps(manifest).encode(),
        check=True,
    )


def packed_image_reference(image, limit):
    layout = Path(tempfile.gettempdir()) / "tianyi-packed-cache"
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identity = hashlib.sha256(f"{image}:{limit}:{version}".encode()).hexdigest()
    return f"ocidir://{layout}:{identity}"


def publish(image, reference, limit=LAYER_BYTES):
    packed = packed_image_reference(image, limit)
    present = subprocess.run(
        ["regctl", "image", "digest", packed],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if present.returncode:
        config = json.loads(subprocess.check_output(["crane", "config", image]))
        with export_rootfs(image) as rootfs:
            pack_rootfs(rootfs, config, packed, limit)
    copy_image(packed, reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("reference")
    args = parser.parse_args()
    publish(args.image, args.reference)


if __name__ == "__main__":
    main()

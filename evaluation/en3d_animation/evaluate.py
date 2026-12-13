import argparse
import json
import struct
from pathlib import Path

EXPECTED = {"meshes": 1, "skins": 1, "animations": 1, "animation_channels": 38}


def score(path):
    with path.open("rb") as stream:
        magic, version, length, chunk_length, chunk_type = struct.unpack(
            "<4sIII4s", stream.read(20)
        )
        if (magic, version, length, chunk_type) != (
            b"glTF",
            2,
            path.stat().st_size,
            b"JSON",
        ):
            raise ValueError(f"Invalid GLB header in {path}")
        content = json.loads(stream.read(chunk_length))

    meshes = content.get("meshes", [])
    skins = content.get("skins", [])
    animations = content.get("animations", [])
    counts = {
        "meshes": len(meshes),
        "skins": len(skins),
        "animations": len(animations),
        "animation_channels": sum(
            len(animation["channels"]) for animation in animations
        ),
    }
    return {
        "metric": "animation_export_valid",
        "value": int(counts == EXPECTED),
        **counts,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Check the En3D SwingDancing GLB against the reference export structure."
    )
    parser.add_argument("glb", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.glb), indent=2))


if __name__ == "__main__":
    main()

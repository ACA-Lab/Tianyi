import argparse
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from generate_skeleton import gen_skeleton_bvh
from huggingface_hub import snapshot_download

REPO_ID = "dylanebert/En3D-human-animation"
REVISION = "54b7826c0d32d7f813d13fc9347d0db77c19f63e"
EXAMPLE = "3D-assets/3f2a7538253e42a8"


def export_animation(output):
    assets = Path(
        snapshot_download(
            REPO_ID,
            revision=REVISION,
            allow_patterns=[
                f"{EXAMPLE}/body.obj",
                f"{EXAMPLE}/body.png",
                "3D-assets/SwingDancing.npy",
                "3D-assets/skeleton.npy",
                "3D-assets/smpl.pkl",
                "skinning.py",
            ],
        )
    )
    action = assets / "3D-assets/SwingDancing.npy"
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="en3d-animation-") as temporary:
        work = Path(temporary)
        for name in ("body.obj", "body.png"):
            shutil.copyfile(assets / EXAMPLE / name, work / name)
        gen_skeleton_bvh(str(assets), str(action.parent), str(work), str(action))
        subprocess.run(
            [
                "blender",
                "-b",
                "--python-exit-code",
                "1",
                "-P",
                str(assets / "skinning.py"),
                "--",
                "--input",
                str(work),
                "--gltf_path",
                str(output),
                "--action",
                str(action),
            ],
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Export the En3D SwingDancing avatar animation as GLB."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_animation(args.output)


if __name__ == "__main__":
    main()

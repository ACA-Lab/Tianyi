import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

from torch.hub import download_url_to_file, get_dir

SOURCE = "https://api.github.com/repos/SkyworkAI/Matrix-Game/contents/"
REVISION = "51913b2bfa78a6d54de912b8348b1d318f4d36e2"
LABELS = "Matrix-Game-1/GameWorldScore/GameWorld/third_party/IDM/Bench76"
IDM = "https://openaipublic.blob.core.windows.net/minecraft-rl/idm/"
FRAMES = 13


def fetch(url, path, sha256):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        download_url_to_file(url, str(path), hash_prefix=sha256)
    return path


def fetch_fixture(relative, path, sha256):
    if not path.is_file():
        request = Request(
            f"{SOURCE}{relative}?ref={REVISION}",
            headers={"Accept": "application/vnd.github.raw+json"},
        )
        with urlopen(request, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError(f"GitHub fixture checksum mismatch for {relative}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


def output_path(work_dir, case):
    return work_dir / "generated" / f"{case['id']}_test_{case['action']}.mp4"


def prepare(work_dir, cases):
    jobs = []
    for case in cases:
        image = fetch_fixture(
            case["image"],
            work_dir / "images" / f"{case['id']}{Path(case['image']).suffix}",
            case["image_sha256"],
        )
        jobs.append(
            {
                "image": str(image),
                "controls": {
                    "keyboard": [case["keyboard"]] * FRAMES,
                    "mouse": [case["mouse"]] * FRAMES,
                },
                "output": str(output_path(work_dir, case)),
                "seed": 42,
            }
        )
    (work_dir / "jobs.json").write_text(json.dumps(jobs, indent=2) + "\n")


def evaluate(work_dir, cases):
    import cv2
    from GameWorld.third_party.IDM.IDM_bench import evaluate_IDM_quality

    labels = work_dir / "labels"
    videos = []
    for case in cases:
        name = f"test_{case['action']}.jsonl"
        fetch_fixture(f"{LABELS}/{name}", labels / name, case["label_sha256"])
        path = output_path(work_dir, case)
        capture = cv2.VideoCapture(str(path))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
        if frame_count != FRAMES:
            raise ValueError(f"{path}: expected {FRAMES} frames, found {frame_count}")
        videos.append(str(path))

    cache = Path(get_dir()) / "matrix_game_idm"
    model = fetch(
        IDM + "4x_idm.model",
        cache / "4x_idm.model",
        "0895ec373f7814556e0f0c02e12df2fe04c0e784502126160b8a861b1bc49174",
    )
    weights = fetch(
        IDM + "4x_idm.weights",
        cache / "4x_idm.weights",
        "4f36073204fe22bcaf83d70b0ba058b96012209bb50229e033b85e637d382c0a",
    )
    args = argparse.Namespace(
        model=str(model),
        weights=str(weights),
        jsonl_path=str(labels),
        infer_demo_num=1,
        n_frames=FRAMES - 1,
    )
    (keyboard, camera), records = evaluate_IDM_quality(
        args.model, args.weights, args.jsonl_path, videos, 1, FRAMES - 1, args
    )
    result = {
        "keyboard_precision": float(keyboard),
        "camera_precision": float(camera),
        "total_evaluated_transitions": len(records) * (FRAMES - 1),
        "per_video": records,
    }
    (work_dir / "scores.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare or score the Matrix-Game 15-pair action-control set."
    )
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Download initial images and write inference jobs.",
    )
    args = parser.parse_args()
    cases = json.loads(Path(__file__).with_name("cases.json").read_text())
    if args.prepare:
        prepare(args.work_dir.resolve(), cases)
    else:
        evaluate(args.work_dir, cases)


if __name__ == "__main__":
    main()

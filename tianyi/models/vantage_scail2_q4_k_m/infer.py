"""Generate videos with the Vantage SCAIL-2 Q4_K_M workflow."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output

MODEL = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--requests", type=Path, default=Path("/outputs/requests.jsonl")
    )
    args = parser.parse_args()

    config = json.loads((MODEL / "config.json").read_text())
    graph = json.loads((MODEL / "workflow.json").read_text())
    requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    with TemporaryDirectory(prefix="scail2-pose-") as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"], custom_nodes=config["custom_nodes"])
        with comfy_server(work, config["server_args"]) as server:
            for request in requests:
                graph["5"]["inputs"]["sample_dir"] = request["sample_dir"]
                graph["20"]["inputs"]["noise_seed"] = request["seed"]
                graph["23"]["inputs"]["filename_prefix"] = Path(request["output"]).stem
                save_output(server, work, graph, request["output"], save_node="23")


if __name__ == "__main__":
    main()

"""Generate videos with the Vantage SCAIL-2 Q4_K_M workflow on MLU590."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server

MODEL = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--requests", type=Path)
    inputs.add_argument("--sample-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    config = json.loads((MODEL / "config.json").read_text())
    graph = json.loads((MODEL / "workflow.json").read_text())
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if args.output is None:
            parser.error("--sample-dir requires --output")
        requests = [
            {
                "sample_dir": str(args.sample_dir),
                "seed": args.seed,
                "output": str(args.output),
            }
        ]
    with TemporaryDirectory(prefix="scail2-pose-") as directory:
        work = Path(directory)
        prepare_workspace(work, config["models"])
        prepare_gguf_server(work, config)
        (work / "custom_nodes" / "scail_uniform").symlink_to(
            MODEL / "nodes", target_is_directory=True
        )
        with comfy_server(
            work,
            config["server_args"],
            server_module="tianyi.platforms.MLU_590.vantage_scail2_q4_k_m.server",
        ) as server:
            for request in requests:
                graph["5"]["inputs"]["sample_dir"] = request["sample_dir"]
                graph["20"]["inputs"]["noise_seed"] = request["seed"]
                graph["23"]["inputs"]["filename_prefix"] = Path(request["output"]).stem
                save_output(server, work, graph, request["output"], save_node="23")


if __name__ == "__main__":
    main()

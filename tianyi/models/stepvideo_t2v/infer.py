"""Run the native StepVideo T2V API and four-rank denoising worker."""

import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests

SOURCE = Path("/opt/tianyi/stepvideo-t2v")
CONFIG = Path(__file__).with_name("config.json")


def wait_for_api(server):
    for _ in range(900):
        if (status := server.poll()) is not None:
            raise RuntimeError(f"StepVideo API exited with status {status}")
        try:
            with socket.create_connection(("127.0.0.1", 8080), timeout=1):
                return
        except ConnectionRefusedError:
            time.sleep(1)
    raise TimeoutError("StepVideo API did not start")


def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    checkpoint = snapshot_download(**config["checkpoint"])

    with TemporaryDirectory() as directory:
        work = Path(directory)
        batch = work / "requests.json"
        batch.write_text(json.dumps(requests, ensure_ascii=False))
        server = subprocess.Popen(
            [
                sys.executable,
                SOURCE / "api/call_remote_server.py",
                "--model_dir",
                checkpoint,
            ]
        )
        try:
            wait_for_api(server)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc_per_node=4",
                    "--module",
                    "tianyi.models.stepvideo_t2v._worker",
                    str(batch),
                    checkpoint,
                ],
                check=True,
            )
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait()


if __name__ == "__main__":
    main()

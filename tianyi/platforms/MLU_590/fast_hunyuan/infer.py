"""Sample FastHunyuan clips with Tencent's native HunyuanVideo code on MLU590."""

import json
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from tianyi.models.hunyuan_native import generate_clips
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.hunyuan_video import enable_checkpoint_loading
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/fast_hunyuan/config.json"
CHECKPOINT_HASHES = {
    "hunyuan-video-t2v-720p/transformers/mp_rank_00_model_states.pt": "bcd8c6cc214e17c3b957ad16925027c024d548a691023833281ba635169bc47a",
    "hunyuan-video-t2v-720p/vae/pytorch_model.pt": "95d1fc707c1421ccd88ea542838ab4c5d45a5babb48205bac9ce0985525f9818",
}


def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    root = Path(snapshot_download(**config["checkpoint"]))
    enable_checkpoint_loading(
        {root / name: expected for name, expected in CHECKPOINT_HASHES.items()}
    )
    set_precision()
    generate_clips(
        root, config["sampling"], requests, config["fps"], device=torch.device("mlu:0")
    )


if __name__ == "__main__":
    # Match the optional providers in the archived single-device runtime.
    sys.modules["deepspeed"] = None
    sys.modules["transformer_engine"] = None
    main()

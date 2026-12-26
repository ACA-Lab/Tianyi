"""Fetch the V-Express checkpoints and the face models used for AVSpeech."""

import os
from pathlib import Path

from huggingface_hub import snapshot_download


def face_models():
    # InsightFace resolves model names under <root>/models.
    root = Path(os.environ["HF_HOME"]) / "v-express"
    snapshot_download(
        "DavidHoa/buffalo_l",
        revision="9d7dfbba11e47cf2bf1aa92eb61f53172aae07e9",
        allow_patterns="*.onnx",
        local_dir=root / "models/buffalo_l",
    )
    return str(root)


def checkpoints():
    model = Path(
        snapshot_download(
            "tk93/V-Express",
            revision="b42f6b48d86fbe5a94bf1c4e8c95d6a1cfcd06d5",
            allow_patterns=[
                "audio_projection.bin",
                "denoising_unet.bin",
                "motion_module.bin",
                "reference_net.bin",
                "v_kps_guider.bin",
                "model_ckpts/stable-diffusion-v1-5/unet/config.json",
            ],
        )
    )
    vae = snapshot_download(
        "stabilityai/sd-vae-ft-mse",
        revision="31f26fdeee1355a5c34592e401dd41e45d25a493",
        allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
    )
    speech = snapshot_download(
        "facebook/wav2vec2-base-960h",
        revision="22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
        allow_patterns=["*.json", "model.safetensors", "vocab.txt"],
    )
    return model, vae, speech

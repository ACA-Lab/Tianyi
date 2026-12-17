"""Run the author's Qwen3-VL encoder with the CPU PyTorch build."""

import json
import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path


def encode_text(weight, prompt, negative_prompt, keep_encoder_loaded):
    import numpy as np
    import torch

    root = Path("/opt/tianyi")
    paths = (
        root / "cosmos-h-resize",
        root / "bonsai-gemlite/deps",
        root / "lingbot-comfy/ComfyUI_Rebels_LingBot",
        root / "quantstack/comfy",
        root / "pid/deps",
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)))
    request = {
        "encoder_name": Path(weight).name,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "keep_encoder_loaded": keep_encoder_loaded,
    }
    data = subprocess.check_output(
        ["/torch/venv3/pytorch_infer/bin/python", __file__, str(Path(weight).parent)],
        env=env,
        input=json.dumps(request).encode(),
    )
    result = {}
    with np.load(BytesIO(data), allow_pickle=False) as arrays:
        for name, array in arrays.items():
            value = torch.from_numpy(array)
            result[name] = (
                value.view(torch.bfloat16) if name.endswith("embeds") else value
            )
    return (result,)


def main():
    from contextlib import redirect_stdout

    with redirect_stdout(sys.stderr):
        import folder_paths
        import numpy as np
        import torch

        folder_paths.add_model_folder_path(
            "text_encoders", sys.argv[1], is_default=True
        )
        from lingbot_nodes import LingBotTextEncode

        # ComfyUI enables BF16 reduction for the math attention backend.
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)
        with torch.inference_mode():
            (result,) = LingBotTextEncode().encode(**json.load(sys.stdin))
        arrays = {}
        for name, value in result.items():
            if name.endswith("embeds"):
                value = value.view(torch.int16)
            arrays[name] = value.numpy()
    buffer = BytesIO()
    np.savez(buffer, **arrays)
    sys.stdout.buffer.write(buffer.getvalue())


if __name__ == "__main__":
    main()

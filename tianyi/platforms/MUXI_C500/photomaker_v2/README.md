# PhotoMaker V2 on MetaX C500

[PhotoMaker V2](https://github.com/TencentARC/PhotoMaker) generates a portrait
from a reference face and a prompt. The C500 runner uses the
[A100 sampling settings](../../../models/photomaker_v2/config.json) with
FP16 SDXL, 12 Euler steps, guidance 5 and a 512 × 768 output. The first four
steps use text alone. The remaining eight include the face embedding.

## Inference

Run this once on an A100 to record the rounding of the math operations
used by the C500 kernels. Copy `outputs/photomaker.npz` to the same location
on the C500 host.

```bash
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.photomaker_v2.capture
```

[Build the shared C500 image and select a card](../README.md#setup).
The first run downloads
[SDXL Base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0),
[PhotoMaker V2](https://huggingface.co/TencentARC/PhotoMaker-V2) and
[buffalo_l](https://huggingface.co/vladmandic/insightface-faceanalysis).

Example input · [portrait.jpg](../../../models/photomaker_v2/portrait.jpg)

```bash
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/photomaker_v2/run.sh \
  --image /workspace/tianyi/models/photomaker_v2/portrait.jpg \
  --prompt 'a portrait photo of a person img in a garden' \
  --output /outputs/portrait.png
```

## Evaluation

Keep `TIANYI_ASSET_DIR` set and run the
[COCO face identity evaluation](../../../../evaluation/coco_face_identity/README.md#photomaker-v2-on-metax-c500).
It measures similarity to the reference portrait across 100 captions.

```bash
python3 -m evaluation.coco_face_identity.evaluate_MUXIC500 --model photomaker_v2
```

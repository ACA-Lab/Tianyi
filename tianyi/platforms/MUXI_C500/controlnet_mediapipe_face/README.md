# ControlNet MediaPipe Face on MetaX C500

[ControlNet MediaPipe Face](https://huggingface.co/CrucibleAI/ControlNetMediaPipeFace/tree/f6ed75cc495674bea8bf7409ef3d0e5bfb7d8c90/diffusion_sd15)
guides Stable Diffusion 1.5 with landmarks extracted from a portrait.
The [A100 settings](../../../models/controlnet_mediapipe_face/config.json)
use FP16, 20 UniPC steps and guidance 7 at 512 × 512.

## Inference

[Build the shared C500 image](../whitebox_cartoonizer/README.md). The first run downloads ControlNet and
[Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
from Hugging Face and [CLIP](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope.

Example input · [portrait.jpg](../../../models/controlnet_mediapipe_face/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/controlnet_mediapipe_face/run.sh \
  --image /workspace/tianyi/models/controlnet_mediapipe_face/portrait.jpg \
  --prompt 'a portrait in soft light' \
  --seed 42 --output /outputs/face.png
```

## Evaluation

The [COCO face mesh evaluation](../../../../evaluation/coco_face_mesh/README.md)
measures how closely the generated mesh follows the source portrait on 11 images.

```sh
python3 -m evaluation.coco_face_mesh.evaluate_MUXIC500
```

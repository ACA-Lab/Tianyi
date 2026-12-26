# ControlNet 1.1 SD 1.5 Anime Lineart on MetaX C500

[Anime Lineart](https://huggingface.co/lllyasviel/control_v11p_sd15s2_lineart_anime/tree/9c03a1c4f055643faa78f5b6869189642b5b8f66)
uses a line drawing to guide the shape and pose of an illustrated character.
The [A100 settings](../../../models/controlnet_sd15_lineart_anime_toonout25/config.json)
use FP16, 512 × 512 pixels, 20 UniPC steps, guidance 7 and control scale 1.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. Supply a white-line
drawing on a black background. The first run downloads ControlNet from
Hugging Face and the [SD 1.5 base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
and [CLIP files](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope.

Example input · [avatar-line.png](../../../models/controlnet_sd15_lineart_anime_toonout25/avatar-line.png)

```sh
bash tianyi/platforms/MUXI_C500/controlnet_sd15_lineart_anime_toonout25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_lineart_anime_toonout25/avatar-line.png \
  --prompt 'Anime illustration of a smiling character.' \
  --seed 42 --output /outputs/character.png
```

## Evaluation

The [evaluation runner](../../../../evaluation/coco_control/README.md#toonout-anime-lineart)
uses the same anime line detector on each of the 25 [ToonOut images](../../../../evaluation/toonout_lineart/README.md)
and its generated result. Mean line F1 with a two-pixel tolerance was
0.750810 on C500 and 0.751932 on A100.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_lineart_anime_toonout25
```

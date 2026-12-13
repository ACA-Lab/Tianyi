# FLUX Isometric 3D LoRA on MLU590

[Isometric 3D](https://huggingface.co/strangerzonehf/Flux-Isometric-3D-LoRA/tree/9a85c3b101e9bd89ea6b64d5dbbaf410bc3afa2b)
adapts FLUX.1-dev to draw miniature scenes in isometric perspective. Start
the prompt with `Isometric 3D` to use the style.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images)
and run from the repository root. The launcher downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/strangerzone_flux_isometric_3d/run.sh \
  --prompt 'Isometric 3D, a park bench under a maple tree' \
  --seed 42 --output /outputs/bench.png
```

The [A100 settings](../../../models/strangerzone_flux_isometric_3d/config.json)
use 28 FlowMatch Euler steps at 1024 × 1024 with guidance 3.5. The transformer
runs in FP16 and the VAE decodes in FP32 on the same MLU.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model strangerzone_flux_isometric_3d
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
verbatim. Both platforms draw the initial noise on the CPU with seeds 42–141.

# ResAdapter v1 SDXL on MetaX C500

ResAdapter lets SDXL generate images at different resolutions. The runner
downloads [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)
from ModelScope, then loads the [v1 SDXL LoRA and UNet normalization weights](https://huggingface.co/jiaxiangc/res-adapter/tree/b690a9798e7a33369e4c6805127df4bb9df19c70/resadapter_v1_sdxl)
from Hugging Face.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to your card's render node. Run from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/resadapter_v1_sdxl/run.sh \
  --prompt 'a mountain climber in a red jacket' \
  --output /outputs/resadapter_v1_sdxl/climber.png
```

## Evaluation

The [GenEval benchmark](../../../../evaluation/geneval/README.md) uses the
first 100 prompts and CPU seeds 42–141. Both platforms use FP16, 512 × 512
images, 50 Euler steps and guidance 7.5. They omit the negative prompt so
SDXL uses zero embeddings for the unconditional input.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model resadapter_v1_sdxl
```

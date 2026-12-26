# InvSR on MetaX C500

InvSR restores an image at 4× resolution in one diffusion step. The first run downloads the [InvSR noise predictor](https://huggingface.co/OAOA/InvSR) and [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo) from Hugging Face. C500 and A100 use the same [InvSR sampler](https://github.com/zsyOAOA/InvSR), FP16 diffusion pipeline and timestep 200.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference) and set `MUXI_RENDER_DEVICE` to your card's render node. From the repository root, run the default v5 predictor on a local image.

Example input · [bench-128.png](../../../models/invsr/bench-128.png)

```sh
bash tianyi/platforms/MUXI_C500/invsr/run.sh \
  --image /workspace/tianyi/models/invsr/bench-128.png --output /outputs/restored.png \
  --variant v5 --seed 42
```

The result is saved to `outputs/restored.png`. Use `--variant diftune` to try the second predictor.

## Evaluation

```sh
python3 evaluation/invsr/evaluate_MUXIC500.py --model invsr
```

On the same [96 Commons portraits](../../../../evaluation/invsr/README.md), C500 scored **20.896013 dB** with v5 and **21.126618 dB** with diftune in mean RGB PSNR.

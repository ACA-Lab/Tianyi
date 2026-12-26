# InstantX SD3.5 Large IP-Adapter on MetaX C500

The [InstantX adapter](https://huggingface.co/InstantX/SD3.5-Large-IP-Adapter)
conditions [SD3.5 Large](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-3.5-large)
on a reference image encoded by [SigLIP](https://huggingface.co/google/siglip-so400m-patch14-384).
The [A100 loader](../../../models/instantx_sd35_large_ip_adapter/infer.py)
downloads the weights and the author's reference image, `assets/1.jpg`.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the assigned render node and put the
[A100 lookup table](../pyramid_flow_sd3/README.md#inference) in `outputs/`.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/instantx_sd35_large_ip_adapter/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

The [shared settings](../../../models/instantx_sd35_large_ip_adapter/config.json)
use 768 × 768 pixels, 24 steps, guidance 5 and adapter scale 0.5.
The model runs in BF16. On C500, attention runs in FP32 and returns BF16.
The SigLIP patch projection accumulates in FP32 on the CPU and rounds
to BF16 before adding the bias.

## Evaluation

Keep the same environment. [GenEval](../../../../evaluation/geneval/README.md)
uses the same reference for all 100 prompts and scores the images on C500.
The mean category accuracy was **0.74375** on C500 and **0.725** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model instantx_sd35_large_ip_adapter
```

# FLUX Midjourney Anime on MetaX C500

The [Midjourney Anime LoRA](https://huggingface.co/brushpenbob/flux-midjourney-anime)
adapts [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
to generate anime illustrations from text. The C500 runner uses the
[A100 pipeline](../../../models/flux_midjourney_anime/infer.py) with BF16
weights, model CPU offload and LoRA scale 1.0.

## Inference

Build the [shared image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the assigned card. The runner downloads the LoRA
and base model on first use.

Follow the [Pyramid-Flow instructions](../pyramid_flow_sd3/README.md#inference)
to export `a100-trig.npz` once. Place it in `outputs/` on the C500 host.
The sampler uses this table to match A100 rounding when it draws initial noise.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/flux_midjourney_anime/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Keep `TIANYI_ASSET_DIR` set. [GenEval](../../../../evaluation/geneval/README.md)
uses the first 100 prompts unchanged and seeds 42–141. Both platforms generate
512 × 512 images with 20 steps, guidance 3.5 and a 256-token limit.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_midjourney_anime
```

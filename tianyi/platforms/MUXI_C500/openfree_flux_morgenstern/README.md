# FLUX Morgenstern LoRA on MetaX C500

The [Morgenstern LoRA](https://huggingface.co/openfree/morgenstern/tree/6ae0be9fe412eefa63f947d2ab2bfae1094ab403)
adapts [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
for text-to-image generation. The BF16 pipeline uses model CPU offload.
The T5 projections run on a host CPU with AVX-512 support.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The runner downloads the
base model and adapter on first use.

Use the [Pyramid-Flow SD3 instructions](../pyramid_flow_sd3/README.md) to
export `a100-trig.npz` once. Put it in `outputs/` on the C500 host.
The sampler uses this table to reproduce A100 rounding for the initial noise.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/openfree_flux_morgenstern/run.sh \
  --prompt "A photo of a bench" --seed 42 --output /outputs/bench.png
```

Sampling uses 512 × 512 pixels, 20 steps, guidance 3.5 and a 256-token T5 limit.

## Evaluation

Keep `TIANYI_ASSET_DIR` set. [GenEval](../../../../evaluation/geneval/README.md)
uses 100 prompts with seeds 42–141 and scores on the GPU. C500 passed
25/80 single-object and 3/20 two-object prompts. Mean category accuracy
was **0.23125** on C500 and **0.22500** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_morgenstern
```

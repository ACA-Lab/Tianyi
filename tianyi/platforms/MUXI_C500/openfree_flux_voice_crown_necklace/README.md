# FLUX Voice Crown Necklace LoRA on MetaX C500

The [Voice Crown Necklace LoRA](https://huggingface.co/openfree/voice-crown-necklace/tree/01a787a6ad1c8ada6ac1653fda9007323ece6270)
adapts [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
for text-to-image generation. The BF16 pipeline uses model CPU offload.
The first T5 block rounds each partial output projection to BF16.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The runner downloads the
base model and adapter on first use.

Use the [Pyramid-Flow SD3 instructions](../pyramid_flow_sd3/README.md) to
export `a100-trig.npz` once. Put it in `outputs/` on the C500 host.
The sampler uses this table to reproduce A100 rounding for the initial noise.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/openfree_flux_voice_crown_necklace/run.sh \
  --prompt "A photo of a bench" --seed 42 --output /outputs/bench.png
```

Sampling uses 512 × 512 pixels, 20 steps, guidance 3.5 and a 256-token T5 limit.

## Evaluation

Keep `TIANYI_ASSET_DIR` set. [GenEval](../../../../evaluation/geneval/README.md)
uses 100 prompts with seeds 42–141 and scores on the CPU. C500 passed
77/80 single-object and 13/20 two-object prompts. Mean category accuracy
was **0.80625** on C500 and **0.77500** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_voice_crown_necklace
```

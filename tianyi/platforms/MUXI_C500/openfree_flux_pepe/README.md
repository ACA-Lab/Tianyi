# FLUX Pepe LoRA on MetaX C500

The [Pepe LoRA](https://huggingface.co/openfree/pepe/tree/1fd59fefe05048d3ab24f18391683e27a0e53590)
adapts [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
for text-to-image generation. The BF16 pipeline uses model CPU offload.
T5 rounds each partial output projection to BF16.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The runner downloads the
base model and adapter on first use.

Use the [Pyramid-Flow SD3 instructions](../pyramid_flow_sd3/README.md) to
export `a100-trig.npz` once. Put it in `outputs/` on the C500 host.
The sampler uses this table to reproduce A100 rounding for the initial noise.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/openfree_flux_pepe/run.sh \
  --prompt "A photo of a bench" --seed 42 --output /outputs/bench.png
```

Sampling uses 512 × 512 pixels, 20 steps, guidance 3.5 and a 256-token T5 limit.

## Evaluation

Keep `TIANYI_ASSET_DIR` set. [GenEval](../../../../evaluation/geneval/README.md)
uses 100 prompts with seeds 42–141 and scores on the CPU. C500 passed
69/80 single-object and 8/20 two-object prompts. Mean category accuracy
was **0.63125** on C500 and **0.60625** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_pepe
```

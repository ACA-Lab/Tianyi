# Plushy World FLUX on MetaX C500

[Plushy World FLUX](https://huggingface.co/alvdansen/plushy-world-flux) is a LoRA for generating
plush toys with FLUX.1-dev. The BF16 pipeline uses CPU offload,
20 FlowMatch Euler steps, guidance 3.5 and a 256-token limit at 512 × 512.
The launcher adds the adapter's trigger phrase to each prompt.

## Inference

[Build the shared image](../README.md#setup) and set `MUXI_RENDER_DEVICE`
to the assigned render node. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/flux_plushy_world/run.sh \
  --prompt 'a plush rabbit sitting on a bench' --seed 42 --output /outputs/flux_plushy_world/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with CPU seeds 42–141 and scores one image per prompt.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_plushy_world
```

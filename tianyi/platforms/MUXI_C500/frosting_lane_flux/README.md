# Frosting Lane FLUX on MetaX C500

[Frosting Lane FLUX](https://huggingface.co/alvdansen/frosting_lane_flux) is a LoRA for generating
illustrations in the Frosting Lane style with FLUX.1-dev. The BF16 pipeline uses CPU offload,
20 FlowMatch Euler steps, guidance 3.5 and a 512-token limit at 512 × 512.
The launcher adds the adapter's trigger phrase to each prompt.

## Inference

[Build the shared image](../README.md#setup) and set `MUXI_RENDER_DEVICE`
to the assigned render node. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/frosting_lane_flux/run.sh \
  --prompt 'a bakery on a quiet street' --seed 42 --output /outputs/frosting_lane_flux/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with CPU seeds 42–141 and scores one image per prompt.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model frosting_lane_flux
```

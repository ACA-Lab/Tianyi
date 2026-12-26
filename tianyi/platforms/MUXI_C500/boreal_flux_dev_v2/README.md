# Boreal FLUX Dev v2 on MetaX C500

[Boreal FLUX Dev v2](https://huggingface.co/kudzueye/boreal-flux-dev-v2)
is a LoRA for generating everyday photographs with FLUX.1-dev. Include
`photo` in the prompt to activate its style.

## Inference

Use the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to your card's render node. The first run
downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. The [A100 settings](../../../models/boreal_flux_dev_v2/config.json)
use FP16 for the text encoders and transformer, and FP32 for VAE decoding.

```sh
bash tianyi/platforms/MUXI_C500/boreal_flux_dev_v2/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/boreal_flux_dev_v2/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts
with CPU seeds 42–141. Each image is 1024 × 1024 pixels and takes
28 steps at guidance 3.5.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model boreal_flux_dev_v2
```

C500 and A100 both scored **0.76875** with the CPU detector. Both passed
75 of 80 single-object prompts and 12 of 20 two-object prompts.

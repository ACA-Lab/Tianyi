# FLUX Logo Design on MetaX C500

The [FLUX Logo Design LoRA](https://huggingface.co/prithivMLmods/Logo-Design-Flux-LoRA)
creates logos and typographic marks. It runs on FLUX.1-dev in BF16 at 1024 × 1024
with 50 FlowMatch Euler steps, guidance 3.5 and a 512-token limit.

## Inference

Follow the [C500 setup](../README.md#setup). The runner downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/prithiv_flux_logo_design/run.sh \
  --prompt 'Logo Design, a mountain badge for North Peak' --seed 42 --output /outputs/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts
with CPU seeds 42–141. The score averages single-object
and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prithiv_flux_logo_design
```

# FLUX.1 Schnell on MetaX C500

[FLUX.1 Schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell)
generates 1024 × 1024 images from text in four steps. The [A100 loader](../../../models/flux_checkpoint.py)
downloads the original single-file transformer and pipeline components from
[ModelScope](https://modelscope.cn/models/black-forest-labs/FLUX.1-schnell)
using the [same file list and sampling settings](../../../models/flux_1_schnell/config.json).

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated render node. Use guidance 0,
a maximum sequence length of 256 and a CPU generator.

```sh
bash tianyi/platforms/MUXI_C500/flux_1_schnell/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

C500 keeps the BF16 pipeline on the card. In the first T5 attention block,
the query-key and attention-value products run in FP32 and return BF16.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The GPU detector accepted 80/80 single-object and 17/20
two-object images. Mean category accuracy was **0.925** on C500 and **0.900** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_1_schnell
```

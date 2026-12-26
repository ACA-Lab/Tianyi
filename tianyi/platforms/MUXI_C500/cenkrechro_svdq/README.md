# CenKreChro SVDQ on MetaX C500

[CenKreChro V2.3](https://huggingface.co/spooknik/CenKreChro-SVDQ)
generates images from text with a rank-32 INT4 FLUX transformer. The C500
runner keeps the [A100 sampling settings](../../../models/cenkrechro_svdq/config.json)
and prefetches one transformer block at a time.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to your card's render node. The runner downloads
the transformer from Hugging Face and the [FLUX.1-dev base components](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope. It generates a 1024 × 1024 image in 28 steps with guidance 3.5.

```sh
bash tianyi/platforms/MUXI_C500/cenkrechro_svdq/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The [paired GenEval run](../../../../evaluation/geneval/MUXI_C500.md#cenkrechro-svdq-on-c500)
uses the first 100 prompts and seeds 42–141. The standalone command draws
noise on C500. For the paired run, first capture the BF16 noise on A100
as described in the evaluation guide.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cenkrechro_svdq
```

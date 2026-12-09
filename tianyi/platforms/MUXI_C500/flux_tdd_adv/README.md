# FLUX TDD ADV on MetaX C500

TDD ADV is a distilled LoRA that generates images with FLUX.1-dev in eight steps.
This launcher uses the author's BF16 recipe, fuses the adapter at 0.125 and
uses guidance 2 at 1024 × 1024. [TDD weights and recipe](https://huggingface.co/RED-AIGC/TDD/tree/285176b159c322c04c97b7aaf43a0a9505f303af)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. The launcher downloads the adapter and the fixed FLUX.1-dev base on first
use. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

```sh
bash tianyi/platforms/MUXI_C500/flux_tdd_adv/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Both platforms were re-evaluated with the same 100 GenEval captions, CPU seeds,
and scorer. C500 scored **0.84375** and A100 scored **0.83750**.
[GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_tdd_adv
```

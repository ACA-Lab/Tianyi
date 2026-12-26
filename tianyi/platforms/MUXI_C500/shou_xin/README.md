# Shou Xin on MetaX C500

[Shou Xin](https://huggingface.co/Datou1111/shou_xin) is a FLUX.1-dev LoRA
for pencil sketches. The runner adds the trigger `shou_xin, pencil sketch,`
to each prompt.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/shou_xin/run.sh \
  --prompt 'a sparrow perched on a branch' --seed 42 --output /outputs/shou_xin.png
```

The BF16 pipeline uses 20 steps at 512 × 512, guidance 3.5, a 256-token
limit and a CPU generator.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores one image for each
of the first 100 prompts with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shou_xin
```

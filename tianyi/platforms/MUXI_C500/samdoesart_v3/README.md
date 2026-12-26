# SamDoesArt v3 on MetaX C500

SamDoesArt v3 is a Stable Diffusion checkpoint for stylized digital
illustration. C500 and A100 use FP16, 512 × 512 output, 50 DDIM steps,
guidance scale 7.5 and a seeded CPU generator.
[Published checkpoint](https://huggingface.co/Sandro-Halpo/SamDoesArt-V3/tree/e8829d4fbb6857a53962fc0082e6924a20beef0e)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/samdoesart_v3/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/samdoesart_v3/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.35** and A100 scored **0.35625**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model samdoesart_v3
```

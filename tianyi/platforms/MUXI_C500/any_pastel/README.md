# AnyPastel on MetaX C500

AnyPastel generates pastel-style illustrations from text. Both platforms
use the same published FP16 checkpoint and SD 1.5 configuration with
512 × 512 output, 50 DDIM steps, guidance 7.5 and a seeded CPU generator.
[Published checkpoint](https://huggingface.co/m4gnett/any-pastel/tree/2b99740da406d414a0e778d6f1c2b88b71b684f6)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/any_pastel/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/any_pastel/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.68125** and A100 scored **0.69375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model any_pastel
```

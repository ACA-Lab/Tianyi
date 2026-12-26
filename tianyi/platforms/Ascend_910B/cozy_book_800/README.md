# Cozy Book 800 on Ascend 910B

Use [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) with the [LoRA from Hugging Face](https://huggingface.co/fffiloni/cozy-book-800) and [A100 settings](../../../models/cozy_book_800/config.json).

```bash
bash tianyi/platforms/Ascend_910B/cozy_book_800/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cozy_book_800/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model cozy_book_800
```

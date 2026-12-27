# Chilled Remix v2 on Ascend 910B

The launcher downloads [Chilled Remix v2](https://huggingface.co/sazyou-roukaku/chilled_remix) and runs 20 KDPM2 ancestral steps at 512 × 512.

```bash
bash tianyi/platforms/Ascend_910B/chilled_remix/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/chilled_remix/bench.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model chilled_remix
```

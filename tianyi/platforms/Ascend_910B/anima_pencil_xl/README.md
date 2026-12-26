# Anima Pencil XL v5 on Ascend 910B

Use the [checkpoint](https://huggingface.co/bluepen5805/anima_pencil-XL) with the [A100 settings](../../../models/anima_pencil_xl/config.json).

```bash
bash tianyi/platforms/Ascend_910B/anima_pencil_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/anima_pencil_xl/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model anima_pencil_xl
```

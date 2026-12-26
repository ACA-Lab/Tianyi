# CommonCanvas XL-C on Ascend 910B

Use the [checkpoint](https://huggingface.co/common-canvas/CommonCanvas-XL-C) with the [A100 settings](../../../models/common_canvas_xl_c/config.json).

```bash
bash tianyi/platforms/Ascend_910B/common_canvas_xl_c/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/common_canvas_xl_c/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model common_canvas_xl_c
```

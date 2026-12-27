# Dark Victorian Artstyle on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/proxima/darkvictorian_artstyle) and [A100 settings](../../../models/dark_victorian_artstyle/config.json).

```bash
bash tianyi/platforms/Ascend_910B/dark_victorian_artstyle/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dark_victorian_artstyle/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model dark_victorian_artstyle
```

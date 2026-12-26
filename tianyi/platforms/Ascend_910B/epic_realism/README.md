# epiCRealism on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/emilianJR/epiCRealism) and [A100 settings](../../../models/epic_realism/config.json).

```bash
bash tianyi/platforms/Ascend_910B/epic_realism/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/epic_realism/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model epic_realism
```

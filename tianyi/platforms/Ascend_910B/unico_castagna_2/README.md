# Unico Castagna 2.0 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/Cinnamomo/unico) and [A100 settings](../../../models/unico_castagna_2/config.json).

```bash
bash tianyi/platforms/Ascend_910B/unico_castagna_2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/unico_castagna_2/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model unico_castagna_2
```

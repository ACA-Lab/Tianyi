# Vishu the Cat on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/Apocalypse-19/Vishu-the-Cat) and [A100 settings](../../../models/vishu_the_cat/config.json).

```bash
bash tianyi/platforms/Ascend_910B/vishu_the_cat/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/vishu_the_cat/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model vishu_the_cat
```

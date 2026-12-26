# A Certain Model on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/JosephusCheung/ACertainModel) and [A100 settings](../../../models/a_certain_model/config.json).

```bash
bash tianyi/platforms/Ascend_910B/a_certain_model/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/a_certain_model/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model a_certain_model
```

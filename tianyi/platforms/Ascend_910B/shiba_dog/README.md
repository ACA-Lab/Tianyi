# Shiba Dog on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/ashiqabdulkhader/shiba-dog) and [A100 settings](../../../models/shiba_dog/config.json).

```bash
bash tianyi/platforms/Ascend_910B/shiba_dog/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shiba_dog/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model shiba_dog
```

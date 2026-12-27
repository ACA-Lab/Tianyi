# All-In-One Pixel Model on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/PublicPrompts/All-In-One-Pixel-Model) and [A100 settings](../../../models/all_in_one_pixel_model/config.json).

```bash
bash tianyi/platforms/Ascend_910B/all_in_one_pixel_model/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/all_in_one_pixel_model/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model all_in_one_pixel_model
```

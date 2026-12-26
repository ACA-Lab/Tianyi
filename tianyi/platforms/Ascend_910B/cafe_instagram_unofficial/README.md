# Cafe Instagram Unofficial on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/NoCrypt/cafe-instagram-unofficial) and [A100 settings](../../../models/cafe_instagram_unofficial/config.json).

```bash
bash tianyi/platforms/Ascend_910B/cafe_instagram_unofficial/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cafe_instagram_unofficial/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model cafe_instagram_unofficial
```

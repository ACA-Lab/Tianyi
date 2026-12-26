# Anything Midjourney v4.1 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/Joeythemonster/anything-midjourney-v-4-1) and [A100 settings](../../../models/anything_midjourney_v4_1/config.json).

```bash
bash tianyi/platforms/Ascend_910B/anything_midjourney_v4_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/anything_midjourney_v4_1/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model anything_midjourney_v4_1
```

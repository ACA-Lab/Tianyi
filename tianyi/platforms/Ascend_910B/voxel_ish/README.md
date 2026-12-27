# Voxel-ish on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/plasmo/voxel-ish) and [A100 settings](../../../models/voxel_ish/config.json).

```bash
bash tianyi/platforms/Ascend_910B/voxel_ish/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/voxel_ish/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model voxel_ish
```

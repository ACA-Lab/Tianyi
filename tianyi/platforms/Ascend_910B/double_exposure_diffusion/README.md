# Double Exposure Diffusion on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/joachimsallstrom/Double-Exposure-Diffusion) and [A100 settings](../../../models/double_exposure_diffusion/config.json).

```bash
bash tianyi/platforms/Ascend_910B/double_exposure_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/double_exposure_diffusion/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model double_exposure_diffusion
```

# JWST Deep Space Diffusion on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/dallinmackay/JWST-Deep-Space-diffusion) and [A100 settings](../../../models/jwst_deep_space_diffusion/config.json).

```bash
bash tianyi/platforms/Ascend_910B/jwst_deep_space_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/jwst_deep_space_diffusion/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model jwst_deep_space_diffusion
```

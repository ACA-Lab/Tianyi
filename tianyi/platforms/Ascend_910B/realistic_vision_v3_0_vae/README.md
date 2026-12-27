# Realistic Vision V3.0 VAE on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/SG161222/Realistic_Vision_V3.0_VAE) and [A100 settings](../../../models/realistic_vision_v3_0_vae/config.json).

```bash
bash tianyi/platforms/Ascend_910B/realistic_vision_v3_0_vae/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/realistic_vision_v3_0_vae/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model realistic_vision_v3_0_vae
```

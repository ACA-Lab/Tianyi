# Realistic Vision V4.0 noVAE on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/SG161222/Realistic_Vision_V4.0_noVAE) and [A100 settings](../../../models/realistic_vision_v4_0_novae/config.json).

```bash
bash tianyi/platforms/Ascend_910B/realistic_vision_v4_0_novae/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/realistic_vision_v4_0_novae/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model realistic_vision_v4_0_novae
```

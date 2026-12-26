# Photorealistic Fuen v1 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/claudfuen/photorealistic-fuen-v1) and [A100 settings](../../../models/photorealistic_fuen_v1/config.json).

```bash
bash tianyi/platforms/Ascend_910B/photorealistic_fuen_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/photorealistic_fuen_v1/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model photorealistic_fuen_v1
```

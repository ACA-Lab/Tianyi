# Photorealistic Fuen v1

The A100 evaluation uses the author's Diffusers checkpoint with float16 weights and its DDIM scheduler. Each 512 × 512 image is generated in 50 denoising steps with guidance scale 7.5 and a seeded CPU random generator. [Published model](https://huggingface.co/claudfuen/photorealistic-fuen-v1/tree/24c8c97eec311b2cd5097b5be56e93dcc3a8f40a) · [Configuration](config.json)

Generate one image from the repository root.

```bash
bash tianyi/models/photorealistic_fuen_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/photorealistic_fuen_v1/sample.png
```

Run the complete 100-image evaluation.

```bash
python3 evaluation/geneval/evaluate.py --model photorealistic_fuen_v1
```

The archived GenEval score is **0.5875**. The evaluator accepted 74 of 80 single-object prompts and 5 of 20 two-object prompts. The score is the mean of those two category accuracies. [Evaluation script](../../../evaluation/geneval/evaluate.py)

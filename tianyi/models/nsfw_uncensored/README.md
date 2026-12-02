# NSFW Uncensored

Generate a prompt on one A100.

```sh
bash tianyi/models/nsfw_uncensored/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/nsfw_uncensored/bench.png
```

The archived run loaded the model in FP16. Heartsync publishes the model's VAE configuration. Its archived VAE weights are available byte-for-byte in the pinned Segmind SSD-1B repository. It used EulerDiscreteScheduler, 20 steps, guidance 7 and a CUDA random generator at 768 × 768. [Published checkpoint](https://huggingface.co/Heartsync/NSFW-Uncensored/tree/bb9557b6ffc57b1353ae94685e2650f307b4c19a) · [VAE weight file](https://huggingface.co/segmind/SSD-1B/blob/60987f37e94cd59c36b1cba832b9f97b57395a10/vae/diffusion_pytorch_model.safetensors) · [Sampling parameters](config.json)

Generate and score the 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model nsfw_uncensored
```

The archived detector recorded 64/80 for single objects and 7/20 for two objects. The mean category accuracy is **0.575**. [GenEval protocol](../../../evaluation/geneval/README.md)

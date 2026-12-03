# Flax Midjourney v4 Diffusion

The Flax checkpoint ran in FP32 on one A100. It generated 512 × 512 images with 50 PNDM steps, guidance 7.5, and a JAX key derived from each fixture seed. [Checkpoint](https://huggingface.co/flax/midjourney-v4-diffusion/tree/abd6b3fc366afcb7341dabe0073dd728f59e4c24)

```sh
bash tianyi/models/flax_midjourney_v4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flax_midjourney_v4/bench.png
python3 evaluation/geneval/evaluate.py --model flax_midjourney_v4
```

GenEval accepted 77 of 80 single-object images and 9 of 20 two-object images. Mean category accuracy was **0.70625**. [GenEval protocol](../../../evaluation/geneval/README.md)

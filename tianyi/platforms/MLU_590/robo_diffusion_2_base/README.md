# Robo Diffusion 2 Base on MLU590

[Robo Diffusion 2 Base](https://huggingface.co/nousr/robo-diffusion-2-base/tree/5ecf5c9f4d7c650dc9092114405d462336ca1112) generates robot artwork from text. The first run downloads the checkpoint from Hugging Face.

The [author’s example](https://huggingface.co/nousr/robo-diffusion-2-base/blob/5ecf5c9f4d7c650dc9092114405d462336ca1112/README.md) replaces the bundled PNDM scheduler with Euler. It runs 32 steps at 512 × 512 with guidance 5.

## Inference

```sh
bash tianyi/platforms/MLU_590/robo_diffusion_2_base/run.sh --prompt 'a small robot in a garden' --seed 42 --output /outputs/robo_diffusion_2_base/sample.png
```

## GenEval

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and seeds 42–141.
Both platforms draw the initial noise on CPU and use an empty negative prompt.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model robo_diffusion_2_base
```

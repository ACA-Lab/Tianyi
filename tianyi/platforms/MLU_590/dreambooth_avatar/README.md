# DreamBooth Avatar on MLU590

DreamBooth Avatar is a Stable Diffusion model for avatar generation. The launcher downloads the pinned Diffusers checkpoint. It runs prompt encoding in FP16 on the CPU and transfers the embeddings to MLU590, where denoising and image decoding run. Both platforms use 512 × 512 output, 50 PNDM steps, guidance 7.5 and a CPU noise generator. [Model weights](https://huggingface.co/lambda/dreambooth-avatar/tree/b737195bb22fc810d54d0ea0c48069a071fe3ff5)

## Inference

```sh
bash tianyi/platforms/MLU_590/dreambooth_avatar/run.sh --prompt 'a painted portrait in a studio' --seed 42 --output /outputs/dreambooth_avatar/portrait.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model dreambooth_avatar
```

The aligned GenEval run over 100 prompts scored 0.74375 on MLU590 and 0.76250 on A100.

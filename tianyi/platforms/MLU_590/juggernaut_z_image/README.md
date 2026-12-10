# Juggernaut Z-Image V1 on MLU590

Juggernaut Z-Image V1 is RunDiffusion's Z-Image checkpoint for text-to-image generation. The MLU590 runner uses the same ComfyUI workflow as A100, with a 1024 × 1024 canvas, 35 res_multistep steps, the simple scheduler, and CFG 6. It downloads the pinned checkpoint, Qwen3 text encoder, and VAE from Hugging Face on the first run. [Model card](https://huggingface.co/RunDiffusion/Juggernaut-Z-Image/tree/f0e9f8fabd6c0bc29d4d532bf03c25f229790167)

```sh
bash tianyi/platforms/MLU_590/juggernaut_z_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/juggernaut_z_image/bench.png
```

Run GenEval separately. It generates 100 images on MLU590 and scores them with the shared GenEval CPU runner. The archived MLU590 score was **0.94375**, compared with **0.95000** on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model juggernaut_z_image
```

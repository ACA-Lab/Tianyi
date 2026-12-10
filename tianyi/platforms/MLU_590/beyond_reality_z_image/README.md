# Beyond Reality Super Z-Image 3.0 BF16 on MLU590

Beyond Reality Super Z-Image 3.0 is a Z-Image text-to-image checkpoint tuned for photorealism. The MLU590 runner uses the A100 ComfyUI workflow at 768 × 1024 with 12 Euler steps, the simple scheduler, and CFG 1. On MLU590 the model components can load at their full size using the native ComfyUI memory manager. The runner downloads the pinned BF16 weights, Qwen3 text encoder, and VAE from Hugging Face. [Model card](https://huggingface.co/Nurburgring/BEYOND_REALITY_Z_IMAGE/tree/86c0558acf83072afa3183b10beecda083dece37)

```sh
bash tianyi/platforms/MLU_590/beyond_reality_z_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/beyond_reality_z_image/bench.png
```

The GenEval entry generates 100 images on MLU590 and scores them with the shared GenEval CPU runner. Both platforms scored **0.92500** in the archived runs. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model beyond_reality_z_image
```

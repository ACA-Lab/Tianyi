# FastMochi NF4 on MLU590

FastMochi is an eight-step text-to-video model distilled from Genmo's Mochi 1. The runner downloads the pinned checkpoint and prepares its NF4 weights on CPU at startup. The transformer, text encoder, and VAE run in BF16 on one MLU590. Allow about 20 GB of extra cache space for the temporary BF16 checkpoint. [FastMochi weights](https://huggingface.co/FastVideo/FastMochi-diffusers/tree/92d7fc43102e9ba52d47d49fbab23e79a0d7fdfa)

```sh
bash tianyi/platforms/MLU_590/fastmochi_nf4/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 \
    --output /outputs/fastmochi_nf4/sample.mp4
```

The evaluation uses 15 VBench prompts, with 163 frames per clip at 848 × 480 and 24 FPS. Both platforms use eight steps and guidance 1.5. The archived scores are **0.616520** on MLU590 and **0.597699** on A100. Packed NF4 weight equality between the bitsandbytes CPU and CUDA paths is unverified. [Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model fastmochi_nf4
```

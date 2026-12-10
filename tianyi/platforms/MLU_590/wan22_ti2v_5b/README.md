# Wan2.2 TI2V 5B Diffusers on MLU590

Wan2.2 TI2V 5B supports text- and image-conditioned video generation. This entry runs the text-to-video workflow and downloads the pinned Diffusers checkpoint from Hugging Face. The transformer and text encoder use BF16 with the original FP32 layers, and the VAE uses FP32. All three run on one MLU590. UniPC solves the small scheduler coefficient systems on CPU. [Checkpoint](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/b8fff7315c768468a5333511427288870b2e9635)

```sh
bash tianyi/platforms/MLU_590/wan22_ti2v_5b/run.sh \
    --prompt 'two cats in boxing gloves spar on a spotlighted stage' \
    --seed 42 --output /outputs/wan22-ti2v.mp4
```

The evaluation uses 15 prompts, with 121 frames per clip at 1280 × 704 and 24 fps. Both platforms use 50 steps, guidance 5, and CPU-seeded noise. The archived VBench scores were **0.649799** on MLU590 and **0.620510** on A100. [Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan22_ti2v_5b
```

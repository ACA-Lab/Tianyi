# LingBot 30B-A3B Q3_K_M on MLU590

[LingBot-Video](https://huggingface.co/realrebelai/LingBot-30B-3B_GGUF_ComfyUI) is a text-to-video model with 30 billion parameters and about 3 billion active per token. The launcher downloads the Q3_K_M weights, Qwen3-VL text encoder and Wan VAE from the [same revisions as A100](../../../models/lingbot_30b_a3b_gguf/config.json).

## Inference

```bash
bash tianyi/platforms/MLU_590/lingbot_30b_a3b_gguf/run.sh \
    --prompt 'A quiet street at dusk' --seed 42 --output /outputs/street.mp4
```

The [author's nodes](https://github.com/RealRebelAI/ComfyUI_Rebels_LingBot/tree/731856c050fb097101030cf467b59f11d43ca015) encode the prompt on CPU. The MLU runs 20 denoising steps with guidance 3 and shift 3, then decodes 21 frames at 832 × 480. The launcher writes a silent H.264 video at 24 fps.

## VBench

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model lingbot_30b_a3b_gguf
```

The evaluator uses seeds 42–56 for the same 15 prompts as A100. It reports the mean of 16 VBench dimensions, with one or two clips per dimension.

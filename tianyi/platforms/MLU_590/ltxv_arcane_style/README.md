# LTXV Arcane Style on MLU590

This LoRA applies Arcane-style animation to LTX-Video 0.9.7 13B. The pipeline uses the same prompt prefix and workflow as A100, with 30 Euler steps, guidance 3, and 41 frames at 768 × 480 and 25 fps. The MLU590 adapter runs the BF16 denoiser and FP32 VAE on the card. [LoRA weights](https://huggingface.co/Cseti/LTXV-13B-LoRA-Arcane-style-v1/tree/5d5366126b6818c860b2d65e4acba5314aae3728)

## Inference

```sh
tianyi/platforms/MLU_590/ltxv_arcane_style/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/arcane.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltxv_arcane_style
```

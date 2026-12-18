# fofr SDXL Emoji

The A100 run applied fofr SDXL Emoji to SDXL Base 1.0 at the default LoRA scale. It used 512 × 512 output, FP16, Euler sampling, 50 steps, guidance 7.5 and a CPU noise generator. [Adapter](https://huggingface.co/fofr/sdxl-emoji/tree/d9adbc1e6d65aa36c5571da9340c53730a4f4eff)

```sh
bash tianyi/models/fofr_sdxl_emoji/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fofr_sdxl_emoji/bench.png
python3 evaluation/geneval/evaluate.py --model fofr_sdxl_emoji
```

The original attention processor keys need conversion before Diffusers can activate the 560 UNet LoRA layers. The corrected [GenEval](../../../evaluation/geneval) run with the byte-identical SvenN weights scored **0.78750** on A100 (78/80 single-object and 12/20 two-object prompts). The evaluation uses unmodified prompts and the default LoRA scale of 1.

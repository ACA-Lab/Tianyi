# Hotshot SDXL-512 on MLU590

[Hotshot SDXL-512](https://huggingface.co/hotshotco/SDXL-512/tree/f2710b284a1c0a8b28dfffc3797cc82cb6ec09fe) is an SDXL fine-tune for generating images near 512 × 512.
The first run downloads the FP32 Diffusers components from Hugging Face.

## Inference

The [preset](../../../models/hotshot_sdxl_512_euler_a/config.json) uses an empty negative prompt,
50 Euler ancestral steps and the Diffusers default guidance of 5. The SDXL size conditioning describes
a 4096 × 4096 source and a 1024 × 1024 target. The output is 512 × 512.

```sh
bash tianyi/platforms/MLU_590/hotshot_sdxl_512_euler_a/run.sh --prompt 'a woman laughing' --seed 42 --output /outputs/hotshot.png
```

## GenEval

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141.
Both platforms draw the initial and ancestral noise with a CPU generator.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model hotshot_sdxl_512_euler_a
```

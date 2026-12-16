# LEGO Minifig XL on MetaX C500

[LEGO Minifig XL](https://huggingface.co/nerijs/lego-minifig-xl) turns
text descriptions into toy minifigures. The runner downloads the LoRA and
[SDXL Base 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0).
It uses the A100 settings of 512 × 512 pixels, LoRA weight 1.0, FP16, 50 Euler
steps, guidance 7.5 and a CPU noise generator.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the assigned render node. Run from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/lego_minifig_xl/run.sh \
    --prompt 'lego minifig of a samurai' --seed 42 --output /outputs/lego_minifig_xl/samurai.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval) runs the first 100 prompts unchanged
at 512 × 512 and scores the results on CPU. The paired evaluation gave a
mean category accuracy of 0.53125 on C500 and 0.54375 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lego_minifig_xl
```

# Mickey 1928 on MetaX C500

Mickey 1928 is an SDXL LoRA trained on stills from three 1928 cartoons.
Include `Mickey` in the prompt to draw the title character.
The first run downloads [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b)
and the [LoRA](https://huggingface.co/Pclanglais/Mickey-1928/tree/e4700b8de64b68371bf3f6b2cf408ddcd32d8d01).

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to your card's render node. Run from the
repository root.

```bash
bash tianyi/platforms/MUXI_C500/mickey_1928/run.sh \
  --prompt 'drawing of Mickey, theater in background' --seed 42 \
  --output /outputs/mickey_1928/example.png
```

Both platforms use the [same configuration](config.json) for the full run.
Each prompt produces one 512 × 512 image with 50 Euler steps, guidance 7.5,
LoRA scale 1.0 and a seeded CPU generator. The pipeline runs in FP16
and decodes with the VAE in FP32.

This run uses the Hugging Face VAE and disables watermarking. The default
A100 script uses the ModelScope build with a different VAE.
To reproduce the reference in an A100 environment with Diffusers 0.36.0,
run the same Python entry point with the same arguments.

```bash
python3 -m tianyi.platforms.MUXI_C500.mickey_1928.infer \
  --prompt 'drawing of Mickey, theater in background' --seed 42 \
  --output outputs/mickey_1928/example.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 553 original
prompts and seeds 42–594 on both platforms.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mickey_1928 --full
```

The runner saves images and scores in
`outputs/mickey_1928/geneval553_muxic500/`. Add `--score-only`
to reuse the generated images.

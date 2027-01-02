# FLUX Yarn Art LoRA on MetaX C500

Yarn Art adds a knitted texture to images generated with FLUX.1-dev.
The launcher uses BF16, 512 × 512 pixels, 20 steps and guidance 3.5.
[FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) ·
[Yarn Art LoRA](https://huggingface.co/linoyts/yarn_art_Flux_LoRA/tree/fe3f1bf5585105f4942c822799848b20a0b0cf04)

## Inference

[Build the shared image and select a C500](../README.md#setup). Place the
[shared A100 rounding table](../pyramid_flow_sd3/README.md#inference) in
`outputs/` as `a100-trig.npz` for the initial noise. The launcher downloads
the weights on first use, encodes each prompt with BF16 T5 on CPU and runs
the denoiser and VAE on C500.

```sh
bash tianyi/platforms/MUXI_C500/flux_yarn_art/run.sh \
  --prompt 'a knitted yarn sculpture of an orange cat' --seed 42 \
  --output /outputs/flux_yarn_art/cat.png
```

## Evaluation

Keep the table in place. [GenEval](../../../../evaluation/geneval/README.md)
runs the first 100 prompts with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_yarn_art
```

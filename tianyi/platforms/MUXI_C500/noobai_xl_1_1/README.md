# NoobAI XL 1.1 on MetaX C500

[NoobAI XL 1.1](https://huggingface.co/Laxhar/noobai-XL-1.1) is an SDXL
text-to-image model trained on tagged illustrations. The runner downloads
the Diffusers components from Hugging Face and uses the author's Euler a
sampler with 30 steps, guidance 6 and an 832 × 1216 canvas.

## Generate an image

Build the [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and
select one card. Run from the repository root.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/noobai_xl_1_1/run.sh \
  --prompt 'a stone bridge over a forest stream' --seed 42 \
  --output /outputs/noobai_xl_1_1/bridge.png
```

## Evaluate on GenEval

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model noobai_xl_1_1
```

The [GenEval evaluator](../../../../evaluation/geneval/README.md) generates one
image per prompt with CPU seeds 42–141. It averages single-object and two-object
accuracy. To generate the same example on A100 with this configuration, run
the same Python entry point in the A100 image.

```sh
bash scripts/run_a100.sh a100-cu124-py310 python3 -m tianyi.platforms.MUXI_C500.noobai_xl_1_1.infer \
  --prompt 'a stone bridge over a forest stream' --seed 42 \
  --output /outputs/noobai_xl_1_1/bridge-a100.png
```

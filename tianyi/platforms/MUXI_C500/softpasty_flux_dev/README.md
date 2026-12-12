# Softpasty FLUX Dev on MetaX C500

Softpasty is a text-to-image LoRA for FLUX.1-dev. The first run downloads
the [adapter from Hugging Face](https://huggingface.co/alvdansen/softpasty-flux-dev/tree/aeeeb212bcf49d125d2659d0d2e16aa0e9727acd)
and the [base model from ModelScope](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev).

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) and run this
command from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/softpasty_flux_dev/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The launcher uses the [A100 settings](../../../models/softpasty_flux_dev/config.json)
with BF16 weights, model CPU offload and LoRA scale 1.0. Each 512 × 512
image takes 20 steps with guidance 3.5 and a 256-token limit.

## Evaluation

Run [GenEval](../../../../evaluation/geneval/README.md) on the first 100
prompts. Both platforms seed the device generator from 42 to 141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model softpasty_flux_dev
```

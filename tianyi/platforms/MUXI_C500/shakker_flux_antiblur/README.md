# Shakker FLUX AntiBlur on MetaX C500

[AntiBlur](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-AntiBlur/tree/e9177c0e3a2e5f7bad2971529ee5e7672581b463)
is a LoRA for [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
that keeps distant objects in focus for greater depth of field. It needs no trigger word.
The [inference settings](config.json) use BF16 and fuse the LoRA at strength 1.5.
The model generates 768 × 1024 images in 24 FlowMatch Euler steps with guidance 3.5.

## Inference

Run from the repository root with the [shared C500 image](../README.md#setup).
The first run downloads the base model from ModelScope and the LoRA from
Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/shakker_flux_antiblur/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_flux_antiblur/bench.png
```

## Evaluation

Generate one image for each of the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
using CPU seeds 42 to 141. The evaluator scores the images on the same C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_antiblur
```

For the 24-step comparison, use the BF16 FLUX image on A100 and
fuse AntiBlur at strength 1.5. See the [paired GenEval commands](../../../../evaluation/geneval/MUXI_C500.md#paired-shakker-flux-runs-on-a100).

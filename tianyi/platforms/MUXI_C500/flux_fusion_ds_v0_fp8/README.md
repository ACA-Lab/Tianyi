# FLUX Fusion DS v0 FP8 on MetaX C500

FLUX Fusion DS merges FLUX.1-schnell and FLUX.1-dev for text-to-image
generation. The [author](https://huggingface.co/Anibaaal/Flux-Fusion-DS-merge-gguf-nf4-fp4-fp8-fp16/blob/94fdba188396c46afd25e0ea8eb803f7b4b9fb4d/README.md)
recommends 4–8 steps. The [A100 benchmark](../../../models/flux_fusion_ds_v0_fp8/config.json)
and C500 both use 28 steps at 1024 × 1024 with guidance 3.5.

## Inference

Use the shared `tianyi:muxic500` image and set `MUXI_RENDER_DEVICE` to the
allocated render node. The first run downloads the
[all-in-one checkpoint](https://huggingface.co/Anibaaal/Flux-Fusion-DS-merge-gguf-nf4-fp4-fp8-fp16/tree/94fdba188396c46afd25e0ea8eb803f7b4b9fb4d)
and the [FLUX.1-dev configuration and tokenizers](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev).
Both platforms load the checkpoint in FP16. T5 keeps its feed-forward
output projections in FP32, and both platforms decode with the FP32 VAE.

```sh
bash tianyi/platforms/MUXI_C500/flux_fusion_ds_v0_fp8/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/flux_fusion_ds_v0_fp8/bench.png
```

## Evaluation

Generate one image for each of the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with CPU seeds 42–141. The score averages single-object and two-object accuracy.

C500 scored 0.84375 (75/80 single-object and 15/20 two-object prompts).
A100 scored 0.85625 (77/80 single-object and 15/20 two-object prompts).

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_fusion_ds_v0_fp8
```

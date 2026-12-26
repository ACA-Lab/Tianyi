# MosaicArt on MetaX C500

[MosaicArt](https://huggingface.co/Guizmus/MosaicArt/tree/7089e2a9dce808bcf792d8303cb46095031ae8bf)
is a text-to-image model for mosaic-style illustrations. It uses the
[A100 configuration](../../../models/mosaic_art/config.json) with FP16
weights, 50 DDIM steps, guidance 7.5 and an empty negative prompt.
The C500 text encoder uses eager attention with CLIP’s causal mask.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The runner
downloads the Diffusers checkpoint and generates a 512 × 512 image.

```sh
bash tianyi/platforms/MUXI_C500/mosaic_art/run.sh \
  --prompt 'a mosaic of a tree beside a river' --seed 42 --output /outputs/mosaic.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts with CPU seeds 42–141. Both platforms scored 75/80 on single
objects and 5/20 on two objects, for a category mean of 0.59375.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mosaic_art
```

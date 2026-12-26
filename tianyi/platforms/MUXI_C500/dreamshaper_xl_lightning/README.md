# DreamShaper XL Lightning on MetaX C500

DreamShaper XL Lightning is a text-to-image model based on Stable Diffusion
XL. The [model card](https://huggingface.co/Lykon/dreamshaper-xl-lightning/tree/561086c22aba3925b1e8803a73857f061635c7c3)
shows a four-step DPM-Solver example with guidance 2. For GenEval, both
platforms use the
[A100 benchmark settings](../../../models/dreamshaper_xl_lightning/config.json)
of 512 × 512, 50 Euler steps, guidance 7.5 and an empty negative prompt.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated render node and run from the
repository root with the shared `tianyi:muxic500` image. The first run
downloads the FP16 Diffusers components from Hugging Face. The text encoders
and U-Net run in FP16, and the VAE decodes in FP32.

```sh
bash tianyi/platforms/MUXI_C500/dreamshaper_xl_lightning/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/dreamshaper_xl_lightning/bench.png
```

## Evaluation

Generate and score one image per prompt for the first 100
[GenEval prompts](../../../../evaluation/geneval/README.md).
Both platforms use CPU seeds 42–141.

C500 scored 0.84375 (79/80 single-object and 14/20 two-object prompts).
A100 scored 0.85 (80/80 single-object and 14/20 two-object prompts).

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dreamshaper_xl_lightning
```

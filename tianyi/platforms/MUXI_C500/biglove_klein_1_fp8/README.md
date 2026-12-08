# BigLoveKlein1 FP8 on MetaX C500

BigLoveKlein1 FP8 generates images from text with the FLUX.2 Klein
workflow. Both platforms use the same FP8 transformer checkpoint and
assemble the Qwen3 8B text encoder from its four BF16 shards. The workflow
uses 768 × 768 images, four Euler steps on the Flux2 schedule, guidance 1
and a CPU seed.
[Transformer weights](https://huggingface.co/Granddyser/flux-klein-9b-Biglove-Collection/tree/6f20a399ba143d389eb3a84621294d1a1253d18f) ·
[Text encoder weights](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-base-9B/files?Revision=7f8ed8ad7bf5edb595bd778bc91f3fb377134f8e)

Run from the repository root with the shared C500 image. The first run
downloads the pinned weights. ComfyUI needs about 16.4 GB of temporary
disk space for the merged text encoder.

```sh
bash tianyi/platforms/MUXI_C500/biglove_klein_1_fp8/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/biglove.png
```

The evaluator uses the same 100 GenEval prompts and seeds as A100. Both
platforms scored 1.00000.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model biglove_klein_1_fp8
```

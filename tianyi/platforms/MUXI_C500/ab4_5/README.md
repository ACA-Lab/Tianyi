# AB4.5 on MetaX C500

AB4.5 is a Stable Diffusion 1.5 checkpoint for anime-style illustrations.
The C500 launcher uses the [A100 loader](../../../models/ab4_5/infer.py) with
the [author's settings](https://huggingface.co/aioe/AB4.5_AC0.2/blob/eefa5b2fc8779beb5e225df8c3dec7785d99b30c/README.md).
It generates 512 × 512 images in FP16 with 30 KDPM2 ancestral steps and Karras sigmas.
Diffusers `clip_skip=1` selects the penultimate CLIP layer.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) and run from the
repository root. The first run downloads the checkpoint, SD 1.5 configuration
and CLIP files from the Hugging Face revisions in [config.json](config.json).

```sh
bash tianyi/platforms/MUXI_C500/ab4_5/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/ab4_5/bench.png
```

## Evaluation

For a paired A100 run, use the same configuration with the A100 loader.
This sets guidance to 13 and includes the author's negative prompt.
The default A100 configuration uses guidance 8 and omits the negative prompt.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.ab4_5.infer \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/ab4_5/a100.png
```

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ab4_5
```

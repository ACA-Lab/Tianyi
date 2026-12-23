# AB4.5 on MetaX C500

AB4.5 is a Stable Diffusion 1.5 checkpoint for anime-style illustrations.
The C500 launcher uses the [SD 1.5 loader](../../../models/stable_diffusion.py) with
the [author's settings](https://huggingface.co/aioe/AB4.5_AC0.2/blob/eefa5b2fc8779beb5e225df8c3dec7785d99b30c/README.md).
It generates 512 × 512 images in FP16 with 30 KDPM2 ancestral steps,
Karras sigmas and guidance 13. A CPU generator supplies the initial noise and
the noise at each step.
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

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts
with seeds 42–141. The score averages the single-object and two-object
success rates.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ab4_5
```

# Van Gogh Diffusion on MetaX C500

[Van Gogh Diffusion](https://huggingface.co/dallinmackay/Van-Gogh-diffusion)
generates images in the style of Van Gogh from a text prompt. It uses the
[A100 configuration](../../../models/van_gogh_diffusion/config.json) with
FP16 weights, the bundled VAE, 25 PNDM steps and guidance 7.5 at 512 × 512.

## Inference

[Build the shared image and select a C500](../README.md#setup). The first
run downloads the model from Hugging Face. Place the
[shared A100 rounding table](../pyramid_flow_sd3/README.md#inference)
in `outputs/` as `a100-trig.npz`. The sampler uses it for the initial noise.
Run from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/van_gogh_diffusion/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Keep the table in place and the same card selected. [GenEval](../../../../evaluation/geneval/README.md)
runs the first 100 prompts with seeds 42–141, scores the images on the C500
and averages the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model van_gogh_diffusion
```

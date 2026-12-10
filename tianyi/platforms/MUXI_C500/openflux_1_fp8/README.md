# OpenFLUX.1 FP8 on MetaX C500

OpenFLUX.1 is a text-to-image model that supports classifier-free guidance.
Both platforms use the original scaled FP8 checkpoint and the same ComfyUI
graph. The graph generates 1024 × 1024 images using 28 Euler steps, the simple
schedule and CFG 3.5 with the author's negative prompt.
[OpenFLUX.1 checkpoint](https://huggingface.co/ostris/OpenFLUX.1/tree/fb984a0999ba79021827357f178f82062bc7a436)

Run from the repository root using the shared C500 image. Accept the
FLUX.1-dev terms on Hugging Face and provide `HF_TOKEN` for the first
download of its VAE. The launcher also downloads the two text encoders.
[FLUX.1-dev VAE](https://huggingface.co/black-forest-labs/FLUX.1-dev/tree/45d95c497444bbaebe766e1528792fc9158c0c3a)

```sh
bash tianyi/platforms/MUXI_C500/openflux_1_fp8/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/openflux.png
```

The evaluator uses 100 GenEval prompts and seeds 42–141 on both platforms.
Mean category accuracy was 0.91875 on A100 and 0.94375 on C500.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openflux_1_fp8
```

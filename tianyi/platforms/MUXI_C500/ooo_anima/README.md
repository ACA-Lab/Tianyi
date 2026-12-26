# OOO Anima v10 on MetaX C500

OOO Anima v10 generates images from text with the Anima text encoder
and VAE. The shared ComfyUI sampler runs the denoiser in BF16 and uses
40 Euler ancestral steps on the simple schedule at 1024 × 1024, with
guidance 4.5. The seed is used for the initial CPU noise and the
device-side ancestral sampler.
[Model weights](https://huggingface.co/oron1208/OOO_Anima/tree/ec1ffbef9ebecc32dcad56ee3fa4c2214e215bfc) ·
[Anima encoder and VAE](https://huggingface.co/circlestone-labs/Anima/tree/f973fc41ec7545364ac9776c2440285f43ff2a30)

Run from the repository root with the shared C500 image. The first run
downloads the three pinned files.

```sh
bash tianyi/platforms/MUXI_C500/ooo_anima/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/ooo-anima.png
```

The evaluator uses the same 100 GenEval prompts and seeds as A100. Mean
category accuracy was 0.76250 on A100 and 0.79375 on C500.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ooo_anima
```

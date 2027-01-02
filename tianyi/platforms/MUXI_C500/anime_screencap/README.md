# AnimeScreenCap on MetaX C500

[AnimeScreenCap](https://huggingface.co/Conflictx/AnimeScreencap) is a textual
inversion embedding for [Stable Diffusion 2.1](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1).
Use the token `AnimeScreenCap` in a prompt to apply the anime style.

## Inference

Follow the [shared C500 setup](../README.md#setup). The C500 kernels use the
same rounding tables as [PhotoMaker V2](../photomaker_v2/README.md#inference).
If you already have `outputs/photomaker.npz`, reuse it. Otherwise run this once
on an A100 and copy the file to `outputs/` on the C500 host.

```bash
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.photomaker_v2.capture
```

On C500, run the following command from the repository root. The first run
downloads the base model and embedding.

```bash
bash tianyi/platforms/MUXI_C500/anime_screencap/run.sh \
  --prompt 'AnimeScreenCap, a riverside town at dusk' --seed 42 \
  --output /outputs/anime_screencap/town.png
```

The [A100 settings](../../../models/anime_screencap/config.json) generate
512 × 512 images with 50 DDIM steps and guidance 7.5. C500 keeps the
weights and latents in FP16. The first 13 steps use FP32 accumulation in
the input convolution, then round back to FP16. The UNet uses fixed blocks
for its projections and output convolution. The shared table matches A100
rounding for the DDIM coefficients.

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#animescreencap-on-metax-c500)
uses the original 100 A100 prompts without the style token. The score measures
object presence under those prompts.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anime_screencap
```

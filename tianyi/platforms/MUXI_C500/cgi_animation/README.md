# CGI Animation on MetaX C500

[CGI Animation](https://huggingface.co/Conflictx/CGI_Animation) adds a
learned style token to [Stable Diffusion 2.1](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1).
The [A100 settings](../../../models/cgi_animation/config.json) use FP16
weights, four DDIM steps and guidance 7.5 at 512 × 512. C500 keeps CLIP
residuals in FP32 between FP16 layer norms and groups UNet channels to
match the archived convolution order.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the assigned card. Follow the
[one-time lookup table instructions](../pyramid_flow_sd3/README.md#inference)
to put `a100-trig.npz` in `outputs/`. C500 uses it to generate the initial
noise from each seed. The launcher downloads the base and embedding.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
tianyi/platforms/MUXI_C500/cgi_animation/run.sh \
  --prompt "a castle on a hill, CGI_Animation" --seed 42 --output /outputs/castle.png
```

## Evaluation

Keep `TIANYI_ASSET_DIR` set. [GenEval](../../../../evaluation/geneval/README.md)
uses the same 100 original prompts as A100. None contains `CGI_Animation`,
so the benchmark measures object generation without activating the style.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cgi_animation
```

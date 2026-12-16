# Leonardo AI Style Illustration on MetaX C500

[Leonardo AI Style Illustration](https://huggingface.co/goofyai/Leonardo_Ai_Style_Illustration) is a LoRA for generating stylized illustrations from text. The shared A100 loader applies the LoRA to [Stable Diffusion XL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) from ModelScope.

## Inference

Build the shared image from the repository root. Set `MUXI_RENDER_DEVICE` to the render node assigned to your card. The first run downloads the LoRA from Hugging Face and caches the base model in the Torch cache.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/leonardo_ai_style_illustration/run.sh \
  --prompt 'an illustrated cobblestone street at dusk' --seed 42 --output /outputs/sample.png
```

The C500 launcher uses the A100 sampling configuration and the same FP16 components. It generates a 512 × 512 image with 50 Euler steps, guidance 7.5 and a CPU generator.

## Evaluation

Follow the [GenEval setup](../../../../evaluation/geneval/README.md) for the prompts and detector weights. The default run generates one image per prompt for the first 100 prompts with seeds 42–141, then scores them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model leonardo_ai_style_illustration
```

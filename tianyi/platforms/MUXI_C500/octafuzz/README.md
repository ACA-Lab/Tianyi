# OctaFuzz on MetaX C500

[OctaFuzz](https://huggingface.co/Lucetepolis/OctaFuzz) is a Stable Diffusion checkpoint for text-to-image generation. The A100 loader reads the text encoder, UNet and VAE directly from the checkpoint and uses the [Stable Diffusion 1.5 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) from ModelScope.

## Inference

Build the shared image from the repository root. Set `MUXI_RENDER_DEVICE` to the render node assigned to your card. The first run downloads the weights to the Hugging Face cache.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/octafuzz/run.sh \
  --prompt 'a lighthouse overlooking a rocky shore' --seed 42 --output /outputs/sample.png
```

Both platforms use FP16 weights and VAE decoding, 512 × 512 images, 50 DDIM steps, guidance 7.5 and a CPU generator. Each prompt produces one image with an empty negative prompt.

## Evaluation

Follow the [GenEval setup](../../../../evaluation/geneval/README.md) for the prompts and detector weights. The default run generates one image per prompt for the first 100 prompts with seeds 42–141, then scores them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model octafuzz
```

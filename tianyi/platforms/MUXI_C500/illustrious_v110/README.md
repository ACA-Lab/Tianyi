# Illustrious v1.1.0 on MetaX C500

[Illustrious v1.1.0](https://huggingface.co/calcuis/illustrious) generates illustrations with the `illustrious_v110.safetensors` checkpoint. C500 runs the same seven-node ComfyUI workflow as A100.

## Inference

Build the shared image from the repository root. Set `MUXI_RENDER_DEVICE` to the render node assigned to your card. The first run downloads the weights to the Hugging Face cache.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/illustrious_v110/run.sh \
  --prompt 'an illustrated fox beside a mountain lake' --seed 42 --output /outputs/sample.png
```

The workflow uses 768 × 768 images, 30 Euler steps with the normal schedule, CFG 6 and denoise 1. The text encoders and UNet use FP16 and the VAE uses BF16. C500 creates the noise and sigma schedule on CPU, rounds GroupNorm statistics to FP16 and adds the UNet convolution biases after projection.

## Evaluation

Follow the [GenEval setup](../../../../evaluation/geneval/README.md) for the prompts and detector weights. The default run generates one image per prompt for the first 100 prompts with seeds 42–141, then scores them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model illustrious_v110
```

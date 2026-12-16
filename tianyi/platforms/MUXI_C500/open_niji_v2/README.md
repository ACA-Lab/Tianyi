# OpenNiji V2 on MetaX C500

[OpenNiji V2](https://huggingface.co/ShoukanLabs/OpenNiji-V2) generates anime illustrations from text. The A100 loader pairs the checkpoint with the [Stable Diffusion 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) and the [CLIP encoder and tokenizer](https://huggingface.co/unsloth/FLUX.1-schnell).

## Inference

Build the shared image from the repository root. Set `MUXI_RENDER_DEVICE` to the render node assigned to your card. The first run downloads the weights to the Hugging Face cache.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/open_niji_v2/run.sh \
  --prompt 'a seaside town at sunset, anime illustration' --seed 42 --output /outputs/sample.png
```

Both platforms use a CPU generator, 512 × 512 images, 50 DDIM steps and guidance 7.5. C500 loads the model in FP16 and decodes the final latents in FP32, then returns FP16 pixels for postprocessing.

## Evaluation

Follow the [GenEval setup](../../../../evaluation/geneval/README.md) for the prompts and detector weights. The default run generates one image per prompt for the first 100 prompts with seeds 42–141, then scores them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model open_niji_v2
```

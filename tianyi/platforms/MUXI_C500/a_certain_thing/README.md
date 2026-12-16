# A Certain Thing on MetaX C500

[A Certain Thing](https://huggingface.co/JosephusCheung/ACertainThing) is a Stable Diffusion model for anime illustrations. The shared loader uses the text encoder, UNet, VAE and scheduler from the published checkpoint.

## Inference

Build the shared image from the repository root. Set `MUXI_RENDER_DEVICE` to the render node assigned to your card. The first run downloads the weights to the Hugging Face cache.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/a_certain_thing/run.sh \
  --prompt 'an illustrated mountain railway in spring' --seed 42 --output /outputs/sample.png
```

Both platforms use 512 × 512 images, 50 DDIM steps, guidance 7.5 and a CPU generator. C500 loads the weights in FP16. The final CLIP LayerNorm and VAE decode compute in FP32 and return FP16 outputs.

## Evaluation

Follow the [GenEval setup](../../../../evaluation/geneval/README.md) for the prompts and detector weights. The default run generates one image per prompt for the first 100 prompts with seeds 42–141, then scores them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model a_certain_thing
```

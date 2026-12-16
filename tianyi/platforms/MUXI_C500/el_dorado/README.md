# El Dorado on MetaX C500

[El Dorado](https://huggingface.co/deadman44/SD_Anime_Merged_Models) is a merged Stable Diffusion checkpoint for anime illustrations. The shared loader uses the [Stable Diffusion 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) and the [CLIP encoder and tokenizer](https://huggingface.co/unsloth/FLUX.1-schnell).

## Inference

Build the shared image from the repository root. Set `MUXI_RENDER_DEVICE` to the render node assigned to your card. The first run downloads the weights to the Hugging Face cache.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/el_dorado/run.sh \
  --prompt 'a mountain village in winter, anime illustration' --seed 42 --output /outputs/sample.png
```

Both platforms use 512 × 512 images, 20 PNDM steps, guidance 7.5 and FP16 weights. The launcher selects the A100-compatible device random generator. C500 carries CLIP residuals in FP32, rounds GroupNorm statistics to FP16 and computes 3 × 3 UNet convolutions as linear projections.

## Evaluation

Follow the [GenEval setup](../../../../evaluation/geneval/README.md) for the prompts and detector weights. The default run generates one image per prompt for the first 100 prompts with seeds 42–141, then scores them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model el_dorado
```

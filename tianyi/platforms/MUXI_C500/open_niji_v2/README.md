# OpenNiji V2 on MetaX C500

[OpenNiji V2](https://huggingface.co/ShoukanLabs/OpenNiji-V2) generates anime illustrations from text. The checkpoint contains the text encoder, UNet and VAE. The [Stable Diffusion 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) supplies the tokenizer and scheduler settings.

## Inference

[Build the shared image](../README.md#setup) from the repository root. Set `MUXI_RENDER_DEVICE` to the render node assigned to your card. The first run downloads the weights to the Hugging Face cache.

```sh
bash tianyi/platforms/MUXI_C500/open_niji_v2/run.sh \
  --prompt 'a seaside town at sunset, anime illustration' --seed 42 --output /outputs/sample.png
```

Both platforms use a CPU generator, 512 × 512 images, 50 PNDM steps and guidance 7.5. All three components run in FP16.

## Evaluation

Follow the [GenEval setup](../../../../evaluation/geneval/README.md) for the prompts and detector weights. The default run generates one image per prompt for the first 100 prompts with seeds 42–141, then scores them on C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model open_niji_v2
```

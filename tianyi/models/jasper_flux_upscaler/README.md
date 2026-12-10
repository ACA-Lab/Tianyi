# Jasper FLUX.1-dev ControlNet Upscaler

The upscaler conditions FLUX.1-dev on a bicubic enlargement of the input image. It uses BF16, model CPU offload, 20 denoising steps, guidance 3.5 and ControlNet strength 0.6. The pinned public base supplies the same 23 model, tokenizer and scheduler files used for evaluation. Hugging Face requires access to the FLUX.1-dev checkpoint. [ControlNet](https://huggingface.co/jasperai/Flux.1-dev-Controlnet-Upscaler/tree/866bf7df8056351506e264551a37a3035e571954) · [Base](https://huggingface.co/black-forest-labs/FLUX.1-dev/tree/45d95c497444bbaebe766e1528792fc9158c0c3a)

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/jasper_flux_upscaler/run.sh --image /workspace/tianyi/models/jasper_flux_upscaler/portrait.jpg --output /outputs/upscaled.png
python3 evaluation/commons_portraits/evaluate.py --model jasper_flux_upscaler
```

One A100 reconstructed 96 portraits at 512 × 512 from 128 × 128 inputs, with empty prompts and CUDA seeds 42–137. Mean full-frame RGB PSNR was **24.453163 dB** and mean SSIM was **0.736304**. [Evaluation](../../../evaluation/commons_portraits/README.md)

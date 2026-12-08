# SDXL Wrong LoRA on MetaX C500

SDXL Wrong LoRA was trained so the negative prompt `wrong` can help steer images away from common visual artifacts. The runner downloads the base, LoRA, and the FP16-corrected VAE used in the archive. It generates 1024 × 1024 images in FP16 with 50 Euler steps, CFG 5, and the same CUDA seed settings as A100. [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Wrong LoRA](https://huggingface.co/minimaxir/sdxl-wrong-lora/tree/c2db0c9d52b109f2eb09bb9175f7a92f8e1c6145) · [VAE files](https://huggingface.co/Linaqruf/animagine-xl-2.0/tree/6591f1e6747818b06e323f3f0ea3afea45edf2c8/vae)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/sdxl_wrong_lora/run.sh \
  --prompt "A photo of a ceramic teapot on a marble counter" \
  --seed 42 --output /outputs/sdxl-wrong-lora.png
```

## Evaluation

The evaluator scores object presence and counts using the 100 GenEval prompts. C500 scored **0.86875** and A100 scored **0.89375**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_wrong_lora
```

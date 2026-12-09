# ERNIE-Image Turbo Q4_K_M on MetaX C500

ERNIE-Image Turbo generates images from text with a native prompt enhancer. The shared A100 workflow keeps the enhancer's seed at 0 and uses a separate request seed for denoising. It generates 1024 × 1024 images in eight Euler steps with guidance 1 and the simple schedule. [Published checkpoint](https://huggingface.co/unsloth/ERNIE-Image-Turbo-GGUF/tree/a38270280633a5d318a9f51c18ef95eefb07c423) · [Prompt enhancer, text encoder and VAE](https://huggingface.co/Comfy-Org/ERNIE-Image/tree/82fe29a5cd056f8b1deebc50570f125bcd4f4bea)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

```sh
tianyi/platforms/MUXI_C500/ernie_image_turbo_q4_k_m/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/ernie.png
```

The [GenEval evaluation](../../../../evaluation/geneval/README.md) uses the same 100 prompts and seeds as A100. The detector scores the single-object and two-object categories on C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ernie_image_turbo_q4_k_m
```

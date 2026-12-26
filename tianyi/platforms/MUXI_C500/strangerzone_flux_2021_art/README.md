# 2021 Art FLUX LoRA on MetaX C500

The 2021 Art adapter applies its illustration style to text-to-image generation with FLUX. The launcher downloads the [adapter](https://huggingface.co/strangerzonehf/Flux-Ultimate-LoRA-Collection/tree/e2583267514bab250c754df20dfc6f2f0af3db6e) and [FLUX checkpoint](https://huggingface.co/StableDiffusionVN/Flux/tree/73676cc30fb036cb8d2d88d4b309175a62563b39). The shared A100 and C500 workflow uses 512 × 512 images, 20 Euler steps and LoRA strengths of 1 for both FLUX and CLIP.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

~~~bash
tianyi/platforms/MUXI_C500/strangerzone_flux_2021_art/run.sh \
  --prompt 'A river at dusk with a small boat' --seed 42 --output /outputs/boat.png
~~~

[GenEval](../../../../evaluation/geneval/README.md) runs the same 100 prompts and seeds as A100 and scores single-object and two-object accuracy.

~~~bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_2021_art
~~~

# MeinaMix V10 on MetaX C500

[MeinaMix V10](https://huggingface.co/Meina/MeinaMix) generates anime-style images from text. The C500 launcher uses the [A100 configuration](../../../models/meina_mix_v10/config.json) with the checkpoint's built-in VAE, an external CLIP text encoder and FP16 weights.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads the checkpoint, [CLIP files](https://huggingface.co/unsloth/FLUX.1-schnell) and [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) from Hugging Face.

~~~sh
bash tianyi/platforms/MUXI_C500/meina_mix_v10/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/meina_mix_v10/bench.png
~~~

The KDPM2 ancestral sampler generates a 512 × 512 image in 20 steps with guidance 7.5, linear timestep spacing and Karras sigmas disabled. C500 tiles the UNet projections and output convolution while keeping a single random stream for the initial noise and each ancestral step.

## Evaluation

Use the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md) with seeds 42 through 141.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model meina_mix_v10
~~~

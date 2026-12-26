# SDXL Perturbed Attention Guidance on MetaX C500

Perturbed Attention Guidance modifies attention in the SDXL UNet mid-block during denoising. This setup generates 1024 × 1024 images with 25 steps, classifier-free guidance 4, PAG scale 3 and FP32 VAE decoding. The launcher downloads the author pipeline and SDXL weights. [Author pipeline][pipeline] · [SDXL base][weights]

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE`.

~~~sh
tianyi/platforms/MUXI_C500/sdxl_perturbed_attention_guidance/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
~~~

The [GenEval evaluation][evaluation] scores one image per prompt on the frozen 100-prompt subset.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_perturbed_attention_guidance
~~~

[pipeline]: https://huggingface.co/multimodalart/sdxl_perturbed_attention_guidance/blob/5c21c5cec8df3de648cc8699a4a4d837a8409c77/pipeline.py
[weights]: https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/geneval/README.md

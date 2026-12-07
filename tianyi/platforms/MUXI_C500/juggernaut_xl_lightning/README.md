# Juggernaut XL Lightning on MetaX C500

Juggernaut XL Lightning is a Stable Diffusion XL checkpoint for text-to-image generation. Both platforms load the same FP16 Diffusers components from Hugging Face and generate 512 × 512 images with 50 Euler steps, guidance 7.5 and a seeded CPU generator. [Published checkpoint](https://huggingface.co/RunDiffusion/Juggernaut-XL-Lightning/tree/9c35e7ca1112b7e567ae7b24400b83935909916d)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/juggernaut_xl_lightning/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/juggernaut_xl_lightning/bench.png
```

The [GenEval benchmark](../../../../evaluation/geneval/README.md) uses the same 100 prompts and seeds on both platforms. The archived score was 0.81875 on C500 and 0.80625 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model juggernaut_xl_lightning
```

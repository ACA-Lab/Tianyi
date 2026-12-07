# Segmind Tiny-SD on MetaX C500

Tiny-SD is a compact text-to-image Stable Diffusion checkpoint. Both platforms use its released FP16 UNet, CLIP text encoder and VAE. Inference generates 512 × 512 images with 50 DPM-Solver steps, guidance 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/segmind/tiny-sd/tree/cad0bd7495fa6c4bcca01b19a723dc91627fe84f)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/tiny_sd/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/tiny_sd/bench.png
```

The archived [GenEval evaluation](../../../../evaluation/geneval/README.md) scored 0.6875 on both C500 and A100 across the frozen 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model tiny_sd
```

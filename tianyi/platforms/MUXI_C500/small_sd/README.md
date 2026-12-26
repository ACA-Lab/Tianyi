# Segmind Small-SD on MetaX C500

Small-SD is a compact Stable Diffusion text-to-image checkpoint. Both platforms use its released FP16 components and DEIS multistep sampler to generate 512 × 512 images in 50 steps. Guidance is 7.5, with an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/segmind/small-sd/tree/f8b087e68071a29bbe85a4b07e6e1e8998d59aa7)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/small_sd/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/small_sd/bench.png
```

The archived [GenEval evaluation](../../../../evaluation/geneval/README.md) scored 0.74375 on C500 and 0.73750 on A100 across the frozen 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model small_sd
```

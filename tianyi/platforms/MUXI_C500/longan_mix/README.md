# LonganMix on MetaX C500

LonganMix is a Stable Diffusion 1.5 checkpoint for text-to-image
generation. The C500 launcher shares the A100 inference code. Both
platforms use FP16, 512 × 512 images, 50 PNDM steps, guidance 7.5 and
CPU-seeded noise. [LonganMix weights](https://huggingface.co/Hemlok/LonganMix/tree/c25a6485de91149a00f5f159618c8882056f5576)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/longan_mix/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/longan_mix/bench.png
```

Evaluate with the same 100 prompts and seeds used on A100. Both platforms
scored **0.5625**. [GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model longan_mix
```

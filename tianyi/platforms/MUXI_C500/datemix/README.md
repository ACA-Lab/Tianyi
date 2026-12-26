# DateMix on MetaX C500

DateMix is a merged Stable Diffusion 1.5 checkpoint for generating
illustrations. C500 shares the A100 inference code and loads the CLIP
encoder, U-Net and VAE from the public DateMix checkpoint. Both
platforms use FP16, 512 × 512 output, 50 DDIM steps, guidance 7,
the penultimate CLIP layer and CPU-seeded noise.
[DateMix checkpoint and recommended settings](https://huggingface.co/Hemlok/DateMix/tree/99635b6d35ce4c7f502bd6964cbdc0b142cac33a)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/datemix/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/datemix/bench.png
```

Evaluate the same 100 prompts and seeds used on A100. With the same
GenEval scorer, C500 scored **0.7625** and A100 scored **0.7375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model datemix
```

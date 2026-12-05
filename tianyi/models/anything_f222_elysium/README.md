# Anything F222 Elysium

```sh
tianyi/models/anything_f222_elysium/run.sh --prompt "a photo of a bench" --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate --model anything_f222_elysium
```

The archived run used `anything-f222-15-elysiumv2-10.ckpt` from Anything Mix. Converting this checkpoint reproduces the archived U-Net, CLIP text encoder and VAE files. The run used one A100, 512 × 512 images, 50 DDIM steps, guidance 7.5 and CPU generators seeded from 42.

Run `M001399-t2i-03` scored **0.74375** on GenEval100, with 79 of 80 single-object prompts and 10 of 20 two-object prompts correct. [Checkpoint](https://huggingface.co/NUROISEA/anything-mix/blob/51922d3ab66fa195877d4caba8a0bdcec955996a/anything-f222-15-elysiumv2-10.ckpt) · [GenEval protocol](../../../evaluation/geneval/README.md)

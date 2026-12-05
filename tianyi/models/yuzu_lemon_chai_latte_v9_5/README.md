# Yuzu Lemon Chai Latte v9.5

```sh
tianyi/models/yuzu_lemon_chai_latte_v9_5/run.sh --prompt "a photo of a bench" --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate --model yuzu_lemon_chai_latte_v9_5
```

The archived GenEval run used the pruned v9.5 checkpoint at 512 × 512 with 50 PNDM steps, guidance 7.5 and CPU generators seeded from 42. The public checkpoint reproduces the archived UNet, CLIP text encoder and VAE component files.

Run `M002079-t2i-01` scored **0.6875** on one A100, with 78 of 80 single-object prompts and 8 of 20 two-object prompts correct. [Checkpoint](https://huggingface.co/thiros/YuzuLemonTea/blob/77a62ead3dc9cc4ce2eba10452c22b89b9ec7e2d/YuzuLemonChaiLatte_v9.5-pruned.safetensors) · [GenEval protocol](../../../evaluation/geneval/README.md)

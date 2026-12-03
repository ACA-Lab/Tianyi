# Z-Image-Turbo Children’s Drawings

Load the author’s LoRA at scale 1 over the BF16 Z-Image-Turbo pipeline. Its 240 down-projection tensors omit alpha, so the loader assigns each its rank, as in the original run. The benchmark generated 512 × 512 images at eight steps and guidance 0 with CPU seeds. Four independent A100 workers each processed 25 consecutive prompts with model CPU offload. [Adapter](https://huggingface.co/ostris/z_image_turbo_childrens_drawings/tree/7fcd66a99149c58741990fca28562a4a581af7a9) · [Configuration](config.json)

```sh
GPU_ID=0 bash tianyi/models/z_image_turbo_childrens_drawings/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/z_image_turbo_childrens_drawings/bench.png
```

GenEval accepted 28/80 single-object and 1/20 two-object images. Mean category accuracy was **0.2**. The formal run used the 100 original GenEval prompts. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model z_image_turbo_childrens_drawings
```

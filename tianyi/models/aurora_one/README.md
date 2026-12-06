# Aurora ONE

The A100 CUDA 12.4 launcher downloads the [Aurora ONE FP16 checkpoint](https://huggingface.co/SweetLuna/Aurora/tree/32ec89306a63bb652166a4e59c98f9f051835e5e) from Hugging Face and loads its embedded UNet, text encoder and VAE in FP16. The archived settings use PNDM with 50 steps and guidance 7.5 at 512 × 512.

```bash
GPU_ID=0 tianyi/models/aurora_one/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/aurora.png
```

```bash
python3 evaluation/geneval/evaluate.py --model aurora_one
```

The archived [GenEval](../../../evaluation/geneval/README.md) run used the first 100 prompts and seeds 42–141. It passed 78 of 80 single-object prompts and 10 of 20 two-object prompts for a category mean of **0.7375**.

# X-mix V2.0

The archived A100 evaluation used the original V2.0 checkpoint with its embedded VAE, 50 PNDM steps and guidance 7.5 at 512 × 512. The text encoder and U-Net ran in FP16 and the VAE decoded in FP32. The launcher downloads the pinned files from Hugging Face. [Checkpoint](https://huggingface.co/les-chien/X-mix/tree/6c366cbfe8cb2ad5773d69fb176351d30a75d1a1)

```bash
GPU_ID=0 tianyi/models/x_mix_v2/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/x_mix.png
```

```bash
python3 evaluation/geneval/evaluate.py --model x_mix_v2
```

The archived 100-prompt run passed 73 of 80 single-object prompts and 8 of 20 two-object prompts, for a category mean of **0.65625**. [GenEval protocol](../../../evaluation/geneval/README.md)

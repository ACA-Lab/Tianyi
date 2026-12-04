# Xynon Experimental12b

The archived A100 evaluation used `experimentals/experimental12b.safetensors` at 512 × 512 with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. The text encoder and U-Net use FP16, with FP32 decoding through the checkpoint’s embedded VAE. The launcher downloads the pinned checkpoint and SD 1.5 configuration from Hugging Face. [Checkpoint](https://huggingface.co/Xynon/models-moved/blob/727433b700966a42d5cb8681a11f326d38db5eff/experimentals/experimental12b.safetensors)

```bash
GPU_ID=0 tianyi/models/xynon_experimental12b/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/sample.png
```

```bash
python3 evaluation/geneval/evaluate.py --model xynon_experimental12b
```

The archived run passed 72 of 80 single-object prompts and 10 of 20 two-object prompts, yielding a category mean of **0.7**. [GenEval protocol](../../../evaluation/geneval/README.md)

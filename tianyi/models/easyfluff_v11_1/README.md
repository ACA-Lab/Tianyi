# EasyFluff V11.1

The archived A100 evaluation used the V11.1 weights with DPM-Solver++, v-prediction, 50 steps and CFG 7.5 at 512 × 512. The checkpoint and SD 1.5 configuration are downloaded from pinned Hugging Face revisions. The text encoder and U-Net use FP16, with FP32 VAE decoding. [Checkpoint](https://huggingface.co/zatochu/EasyFluff/blob/44fc3bd8c631119ea6f731e624009c62a7f1f99e/EasyFluffV11.1.safetensors)

```bash
GPU_ID=0 tianyi/models/easyfluff_v11_1/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/easyfluff.png
```

```bash
python3 evaluation/geneval/evaluate.py --model easyfluff_v11_1
```

The archived run passed 77 of 80 single-object prompts and 9 of 20 two-object prompts, for a category mean of **0.70625**. [GenEval protocol](../../../evaluation/geneval/README.md)

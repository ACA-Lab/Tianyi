# lexa862 FLUX LoRA

Run on one A100 using the CUDA 12.4 image. The FLUX.1-dev base is downloaded from ModelScope and the adapter from Hugging Face. The archived run used FP16 denoising, FP32 VAE decoding, a seeded CPU generator and model CPU offload. [Adapter source](https://huggingface.co/lexa862/NSFWmodel/tree/9a73d0006e0b550523c38cc264c9dda167c23dd9)

```bash
tianyi/models/lexa862_flux_lora/run.sh --prompt 'a photo of a bench' \
  --seed 42 --output outputs/lexa862_flux_lora.png
```

```bash
python3 evaluation/geneval/evaluate.py --model lexa862_flux_lora
```

The archived GenEval100 score was 0.84375 using the dataset prompts as supplied.

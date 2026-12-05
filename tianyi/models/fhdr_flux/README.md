# FHDR FLUX

Run on one A100 using the CUDA 12.4 image. Accept the [checkpoint terms on Hugging Face](https://huggingface.co/kpsss34/FHDR_Uncensored) and set `HF_TOKEN` for automatic download. The archived setup uses 512 × 512 images, FP16 denoising, FP32 VAE decoding, 50 steps and guidance 7.5.

```bash
tianyi/models/fhdr_flux/run.sh --prompt 'a photo of a bench' \
  --seed 42 --output outputs/fhdr_flux.png
```

```bash
python3 evaluation/geneval/evaluate.py --model fhdr_flux
```

The archived GenEval100 score was 0.85625.

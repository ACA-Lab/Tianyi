# AOM3 HLL4 Final

The archived A100 run evaluated `models/AOM3_hll4_final.safetensors` from this multi-checkpoint release. It used the checkpoint’s UNet and VAE with external CLIP-L, 20 PNDM steps, guidance scale 7.5 and CUDA seeds at 512 × 512. The released checkpoint includes its own VAE. When an FP16 decode is entirely NaN, the decoder retries the same latent in FP32 and keeps that precision for subsequent images. The archived run first used this recovery on prompt 46. [Model release](https://huggingface.co/hollowstrawberry/holotard/tree/30323ed714a1ac4f22ea11be2e49f19be7f06545) · [Generation settings](config.json)

```bash
bash tianyi/models/aom3_hll4_final/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/aom3_hll4_final/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.55625**, with 73 of 80 single-object prompts and 4 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model aom3_hll4_final
```

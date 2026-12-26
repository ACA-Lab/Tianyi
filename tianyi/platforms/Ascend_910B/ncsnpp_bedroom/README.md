# NCSN++ Bedroom on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/google/ncsnpp-bedroom-256/tree/c62041310b619c4fd85b78865f91ceca135c3993) and 2,000 FP32 sampling steps.

```bash
bash tianyi/platforms/Ascend_910B/ncsnpp_bedroom/run.sh --seed 42 --output-dir /outputs/ncsnpp_bedroom
```

Score 100 images against 300 LSUN bedroom validation images with Clean-FID and KID.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model ncsnpp_bedroom
```

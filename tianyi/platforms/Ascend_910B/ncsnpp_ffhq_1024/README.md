# NCSN++ FFHQ 1024 on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/google/ncsnpp-ffhq-1024/tree/9f964ad575b55e4d29a4fa5fe6b6e6f51955a0f0) and 2,000 FP32 sampling steps.

```bash
bash tianyi/platforms/Ascend_910B/ncsnpp_ffhq_1024/run.sh --seed 42 --output-dir /outputs/ncsnpp_ffhq_1024
```

Score 100 images against 96 Wikimedia Commons portraits with Clean-FID and KID.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model ncsnpp_ffhq_1024
```

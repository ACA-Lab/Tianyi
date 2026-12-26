# NCSN++ FFHQ 256 on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/google/ncsnpp-ffhq-256/tree/3a2a14b6226883d6ce5458738898d989dcc343eb) and 2,000 FP32 sampling steps.

```bash
bash tianyi/platforms/Ascend_910B/ncsnpp_ffhq_256/run.sh --seed 42 --output-dir /outputs/ncsnpp_ffhq_256
```

Score 100 images against 63 Wikimedia Commons event portraits with Clean-FID and KID.

```bash
python3 -m evaluation.commons_event_portraits.evaluate_ascend910b --model ncsnpp_ffhq_256
```

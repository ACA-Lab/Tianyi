# Cafe Instagram Unofficial

The A100 run used `cafe-instagram-unofficial-test-epoch-9-140k-images-fp32.ckpt` at 512 × 512, with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. The text encoder, U-Net and bundled VAE ran in FP16. [Checkpoint](https://huggingface.co/NoCrypt/cafe-instagram-unofficial/tree/4454119a6414324eb84841e9ea7257c298c286e6)

```bash
bash tianyi/models/cafe_instagram_unofficial/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```bash
python3 evaluation/geneval/evaluate.py --model cafe_instagram_unofficial
```

The archived 100-prompt evaluation passed 76/80 single-object and 5/20 two-object prompts. Mean category accuracy was **0.6**. [GenEval protocol](../../../evaluation/geneval/README.md)

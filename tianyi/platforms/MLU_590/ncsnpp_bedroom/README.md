# Google NCSN++ Bedroom on MLU590

Google NCSN++ Bedroom is a score-based model for 256×256 bedroom images. It runs 2,000 FP32 Score SDE VE steps on the accelerator and draws seeded noise from the CPU generator. [Checkpoint](https://huggingface.co/google/ncsnpp-bedroom-256/tree/c62041310b619c4fd85b78865f91ceca135c3993)

```bash
bash tianyi/platforms/MLU_590/ncsnpp_bedroom/run.sh --seed 42 --count 1 --output-dir /outputs/ncsnpp_bedroom
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model ncsnpp_bedroom
```

The evaluation scores 100 generated images against the 300 LSUN Bedroom validation images. KID is the primary metric. [Dataset and scoring](../../../../evaluation/clean_fid/README.md)

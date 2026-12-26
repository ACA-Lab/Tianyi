# Google NCSN++ Church on MLU590

Google NCSN++ Church is a score-based model for 256×256 LSUN Church Outdoor images. The sampler uses 2,000 Score SDE VE steps. A seeded CPU generator supplies the noise, and the model runs on the selected accelerator. [Checkpoint](https://huggingface.co/google/ncsnpp-church-256/tree/819e60b10ad98bfeac12931806cca04645aa5699)

```bash
bash tianyi/platforms/MLU_590/ncsnpp_church/run.sh --seed 42 --count 1 --output-dir /outputs/ncsnpp_church
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model ncsnpp_church
```

Clean-FID and KID compare 100 outputs with the 300 JPEGs in the LSUN Church Outdoor validation set. [Dataset and scoring](../../../../evaluation/clean_fid/README.md)

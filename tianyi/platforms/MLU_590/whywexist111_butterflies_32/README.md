# whywexist111 Butterflies 32 on MLU590

This DDPM generates 32×32 butterfly images from seeded noise. The A100 and MLU590 evaluations generate four images per batch using the same weights and 1,000-step schedule. [Checkpoint](https://huggingface.co/whywexist111/whywexist111-buterfiles-32/tree/1a17ec0743742b3641261641cb555b0c1fe1f6d0)

```bash
bash tianyi/platforms/MLU_590/whywexist111_butterflies_32/run.sh --seed 42 --count 1 --output-dir /outputs/whywexist111_butterflies_32
```

```bash
python3 evaluation/butterfly/evaluate_MLU590.py --model whywexist111_butterflies_32
```

Clean-FID and KID compare 100 outputs with the 70 original 128×128 Imageomics test PNGs. [Dataset and scoring](../../../../evaluation/butterfly/README.md)

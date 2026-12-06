# GI FastGAN on MLU590

GI FastGAN generates 256×256 endoscopy images from seeded noise. The first three output channels form an RGB image. The fourth is saved to the adjacent `_masks` directory. [Model and checkpoint](https://huggingface.co/deepsynthbody/deepfake_gi_fastGAN/tree/5dcd21b18d67339076b41355e682ed6b5a592b45)

```bash
bash tianyi/platforms/MLU_590/gi_fastgan/run.sh --seed 42 --output-dir /outputs/gi_fastgan
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model gi_fastgan
```

The evaluation computes Clean-FID and KID on 100 generated RGB images and 29 CVC-ClinicDB frames. The reference uses the first frame by ID in each sequence. [Dataset](https://huggingface.co/datasets/berkaytrhn/cvc-clinicdb/tree/07f1aae53befabc313f9435c8b1b9565642a36c8)

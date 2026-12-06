# Modern Architecture 32 on MLU590

This unconditional DDPM generates 32 × 32 RGB architecture images. The FP32 U-Net runs on MLU590 and uses 20 denoising steps with the scheduler from the published checkpoint. [Checkpoint](https://huggingface.co/benlehrburger/modern-architecture-32/tree/850a208a07c817d2ca29075caec648abf7914ea1)

```bash
bash tianyi/platforms/MLU_590/modern_architecture_32/run.sh --seed 42 --count 1 --output-dir /outputs/modern_architecture_32
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model modern_architecture_32
```

The evaluation compares 100 generated images with the same 166 skyscraper and stadium photos used on A100. It downloads the fixed public subset and scores both sets with Clean-FID 0.1.35. Results go to `outputs/modern_architecture_32/clean_fid_mlu590/`. The verified FID was 353.7213 on MLU590 and 354.3198 on A100. [Reference data and scoring](../../../../evaluation/clean_fid/README.md)

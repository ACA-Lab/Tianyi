# Shoe Generator on MLU590

Shoe Generator is an unconditional diffusion model for 128 × 128 footwear images. It uses an FP32 U-Net, 1,000 denoising steps and the DDPM scheduler shipped with the checkpoint. The inference entry downloads the pinned files and runs each seed with a native MLU noise generator. [Checkpoint](https://huggingface.co/Apocalypse-19/shoe-generator/tree/2c2408be314647048f97691178487365c10df14b)

```bash
bash tianyi/platforms/MLU_590/shoe_generator/run.sh --seed 42 --count 1 --output-dir /outputs/shoe_generator
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model shoe_generator
```

The evaluation uses seeds 42–141 and the same 300 UT-Zappos test images as A100. The shared image runs Clean-FID 0.1.35 on CPU and writes FID and KID to `outputs/shoe_generator/clean_fid_mlu590/metrics.json`. The verified FID was 186.0922 on MLU590 and 182.1010 on A100. [Dataset and scoring](../../../../evaluation/clean_fid/README.md)

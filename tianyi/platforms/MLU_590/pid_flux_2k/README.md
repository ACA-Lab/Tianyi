# PiD FLUX 2K on MLU590

NVIDIA's four-step PiD decoder enlarges a low-resolution image by 4× using a caption and the FLUX VAE encoding. This port uses the same BF16 model, CFG 1 and zero latent degradation as the A100 run. The decoder, VAE and caption encoder download from the pinned Hugging Face revisions. [PiD source](https://github.com/nv-tlabs/PiD/tree/2c8814c2b91cc41a2be7809962c891e0d0ccff5f) · [Model weights](https://huggingface.co/nvidia/PiD/tree/1b9b0872cef786e527ecc5f12b5ab2e6a02d55a4/checkpoints)

## Inference

Each row gives the image path relative to the manifest and a caption.

Example inputs · [sample-request.jsonl](../../../models/pid_flux_2k/sample-request.jsonl) · [bench-low-res.jpg](../../../models/pid_flux_2k/bench-low-res.jpg)

```bash
bash tianyi/platforms/MLU_590/pid_flux_2k/run.sh \
  --manifest /workspace/tianyi/models/pid_flux_2k/sample-request.jsonl \
  --output-dir /outputs/restored
```

The command prints the directory containing the upscaled PNGs.

## Evaluation

```bash
python3 evaluation/div2k_pid/evaluate_MLU590.py --model pid_flux_2k
```

The evaluator downloads the official DIV2K bicubic 4× pairs and records RGB PSNR and SSIM for all 100 validation images. [Dataset and scoring](../../../../evaluation/div2k_pid/README.md)

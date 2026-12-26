# Swin2SR Classical 2× on Ascend 910B

Upscale the [sample patch](../../../models/swin2sr_classical_x2/bench-128.png) with the [Hugging Face checkpoint](https://huggingface.co/caidas/swin2SR-classical-sr-x2-64).

```bash
bash tianyi/platforms/Ascend_910B/swin2sr_classical_x2/run.sh --image /workspace/tianyi/models/swin2sr_classical_x2/bench-128.png --output /outputs/upscaled.png
```

Measure RGB PSNR and SSIM on the 100 [DIV2K validation images](../../../../evaluation/div2k_sr/).

```bash
python3 -m evaluation.div2k_sr.evaluate_ascend910b --model swin2sr_classical_x2
```

# DiffBIR v1 general on Ascend 910B

Restore an image at 4× resolution with the [SwinIR and DiffBIR checkpoints](https://huggingface.co/lxq007/DiffBIR), 50 DDIM steps and wavelet color correction.

```bash
bash tianyi/platforms/Ascend_910B/diffbir_v1_general/run.sh --image /workspace/tianyi/models/diffbir_v1_general/portrait.jpg --output /outputs/restored.png --seed 42
```

Measure RGB PSNR and SSIM on 96 [Wikimedia Commons portraits](../../../../evaluation/commons_portraits/sources.jsonl) with seeds 42–137.

```bash
python3 -m evaluation.commons_portraits.evaluate_ascend910b --model diffbir_v1_general
```

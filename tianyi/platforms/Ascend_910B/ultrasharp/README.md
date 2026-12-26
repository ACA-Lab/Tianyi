# UltraSharp on Ascend 910B

Upscale the [sample portrait](../../../models/ultrasharp/portrait.jpg) by 4× with the [Hugging Face checkpoint](https://huggingface.co/Kim2091/UltraSharp).

```bash
bash tianyi/platforms/Ascend_910B/ultrasharp/run.sh --image /workspace/tianyi/models/ultrasharp/portrait.jpg --output /outputs/upscaled.png
```

Measure RGB PSNR and SSIM on 96 [Wikimedia Commons portraits](../../../../evaluation/commons_portraits/).

```bash
python3 -m evaluation.commons_portraits.evaluate_ascend910b --model ultrasharp
```

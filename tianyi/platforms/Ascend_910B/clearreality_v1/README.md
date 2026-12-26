# ClearRealityV1 on Ascend 910B

Upscale the [sample portrait](../../../models/clearreality_v1/portrait.jpg) by 4× with the [Hugging Face checkpoint](https://huggingface.co/Kim2091/ClearRealityV1).

```bash
bash tianyi/platforms/Ascend_910B/clearreality_v1/run.sh --image /workspace/tianyi/models/clearreality_v1/portrait.jpg --output /outputs/upscaled.png
```

Measure RGB PSNR and SSIM on 96 [Wikimedia Commons portraits](../../../../evaluation/commons_portraits/).

```bash
python3 -m evaluation.commons_portraits.evaluate_ascend910b --model clearreality_v1
```

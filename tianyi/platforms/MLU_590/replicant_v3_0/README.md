# Replicant v3.0 on MLU590

[Replicant v3.0](https://huggingface.co/gsdf/Replicant-V3.0/tree/a4f6ee5df5b1f7b28be333a48c924614ddb52842) is a text-to-image checkpoint based on Stable Diffusion 2.1. The launcher downloads the weights from Hugging Face and the [pipeline configuration](<https://modelscope.cn/models/Manojb/stable-diffusion-2-1-base/files?Revision=0e9833715ef10296540586b6aaa0e399c2e008cb>) from ModelScope.

## Inference

Run from the repository root. The text encoder and U-Net run in FP16. The VAE decodes in FP32.

```bash
bash tianyi/platforms/MLU_590/replicant_v3_0/run.sh \
    --prompt 'a flowering tree on a hillside' --seed 42 --output /outputs/replicant_v3_0/sample.png
```

## GenEval

The [settings](../../../models/replicant_v3_0/config.json) match the A100 benchmark at 512 × 512 with 50 PNDM steps, guidance 7.5 and seeds 42–141. The scheduler uses v-prediction.

GenEval generates one image per prompt on MLU590 and scores all 100 images on CPU in the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.75000** on MLU590 and **0.72500** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model replicant_v3_0
```

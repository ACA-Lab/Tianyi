# Replicant test01 on MLU590

[Replicant test01](https://huggingface.co/gsdf/Replicant/tree/a493e7dad4f44017ed03d4d7741abbb7ddef48c3) is an early Replicant text-to-image checkpoint based on Stable Diffusion 2. The launcher downloads the weights from Hugging Face and the [pipeline configuration](<https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2/files?Revision=10c1b4bed6a95ccc82f3710e71e072b1bdf54643>) from ModelScope.

## Inference

Run from the repository root. The text encoder and U-Net run in FP16. The VAE decodes in FP32.

```bash
bash tianyi/platforms/MLU_590/replicant_test01/run.sh \
    --prompt 'a cat on a windowsill' --seed 42 --output /outputs/replicant_test01/sample.png
```

## GenEval

The [settings](../../../models/replicant_test01/config.json) match the A100 benchmark at 512 × 512 with 50 PNDM steps, guidance 7.5 and seeds 42–141. The scheduler uses v-prediction.

GenEval generates one image per prompt on MLU590 and scores all 100 images on CPU in the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.00625** on MLU590 and **0.00625** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model replicant_test01
```

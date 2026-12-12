# Disco Diffusion Style on MLU590

[Disco Diffusion Style](https://huggingface.co/sd-dreambooth-library/disco-diffusion-style/tree/c1bbf9c8e7f66099e8bb402ece196a36651aa640)
is a DreamBooth checkpoint for surreal illustrations. The author uses
the phrase `a photo of ddfusion style` to bring out the learned style.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/disco_diffusion_style/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/disco_diffusion_style/run.sh \
    --prompt 'a photo of ddfusion style, a lighthouse above an ocean of clouds' \
    --seed 42 --output /outputs/lighthouse.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model disco_diffusion_style
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.

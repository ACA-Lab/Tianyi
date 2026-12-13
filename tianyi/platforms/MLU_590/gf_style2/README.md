# Gf_style2 on MLU590

[Gf_style2](https://huggingface.co/xiaolxl/Gf_style2/tree/0ba97a9f34fd7eac063e6075dd7579fbf7a19620)
is a Stable Diffusion model for illustrations inspired by traditional Chinese
costumes and game characters. The launcher downloads the original checkpoint
and SD 1.5 configuration from Hugging Face.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images)
and run from the repository root.

```bash
bash tianyi/platforms/MLU_590/gf_style2/run.sh \
    --prompt 'a scholar beside a lotus pond' --seed 42 --output /outputs/scholar.png
```

The [A100 configuration](../../../models/gf_style2/config.json) sets 30 DPM++ SDE
Karras steps at 768 × 768, guidance 5 and the model card's negative prompt.
The CPU supplies the initial and per-step noise. The text encoder and U-Net
run in FP16 on MLU590, and the bundled VAE decodes in FP32.

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model gf_style2
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The MLU590 detector scores 80 single-object and 20
two-object prompts. The score is the mean of the two category accuracies.

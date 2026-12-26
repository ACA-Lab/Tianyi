# SCAIL-Preview on MLU590

[SCAIL-Preview](https://github.com/zai-org/SCAIL) animates a character from a reference image and a pose video. The 14B model runs across five MLU590 cards using FSDP.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The first run downloads and converts the [checkpoint](https://huggingface.co/zai-org/SCAIL-Preview/tree/664b128c041f58c0c9355da72263801752a936ad). To reproduce the A100 noise, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

Example input · [scail-example](../../../models/scail_preview/scail-example/)

```bash
bash tianyi/platforms/MLU_590/scail_preview/run.sh \
  --condition /workspace/tianyi/models/scail_preview/scail-example \
  --prompt 'A person performs a dance' \
  --seed 42 --output /outputs/dance.mp4
```

The sampler uses 40 UniPC steps, shift 3 and guidance 5. The output plays at 16 fps, at 896 × 512 for landscape references and 512 × 896 for portrait references. Set `MLU_CARDS` to select five cards in ascending order.

## Evaluation

```bash
python3 evaluation/scail_preview_xdance5/evaluate_MLU590.py --model scail_preview
```

The script downloads five [X-Dance](https://huggingface.co/datasets/MCG-NJU/X-Dance) cases and takes the first 65 pose frames from each. It uses seeds 42–46 in the same order as A100. The score averages ten VBench I2V dimensions with a static camera label. It measures video quality and does not assess pose accuracy.

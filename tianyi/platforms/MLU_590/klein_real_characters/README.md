# FLUX.2 Klein Anything to Real Characters on MLU590

This LoRA turns an illustrated character into a realistic portrait. It
uses FLUX.2 Klein 9B in BF16 with adapter weight 0.8, 8 steps and guidance 1.
The text encoder computes masked attention in FP32. Sequential CPU offload
moves weights onto the MLU as each layer runs.

## Inference

Accept the [Klein 9B license](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B)
and set `HF_TOKEN` for an account with access. The first run downloads the
base and [LoRA](https://huggingface.co/WarmBloodAban/Flux2_Klein_Anything_to_Real_Characters/tree/5c522b0ff574a0276e20f9d7b62dcf683fbbba1b)
at the revisions in the [A100 configuration](../../../models/klein_real_characters/config.json).

The pipeline takes the full RGB image and produces
a 512 × 512 edit.

Example input · [avatar.png](../../../models/klein_real_characters/avatar.png)

```bash
bash tianyi/platforms/MLU_590/klein_real_characters/run.sh \
  --image /workspace/tianyi/models/klein_real_characters/avatar.png \
  --prompt 'Render this illustration as a photograph. Keep the pose.' \
  --seed 42 --output /outputs/klein_real_characters/portrait.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model klein_real_characters
```

[ImgEdit Judge](../../../../evaluation/imgedit/README.md) scored all 50
single-turn edits. The mean was **3.81/5 (0.762)** on MLU590 and
**3.89/5 (0.778)** on A100.

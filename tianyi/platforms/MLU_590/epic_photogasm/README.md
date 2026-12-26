# EpicPhotoGasm on MLU590

[EpicPhotoGasm](https://huggingface.co/Yntec/epiCPhotoGasm/tree/1bf292cfcf95e0f055838a71645b2c687c3fd597)
is a Stable Diffusion checkpoint for photorealistic images.
The example specifies a subject, a lens and the lighting.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/epic_photogasm/config.json) sets
512 × 512 output, 50 DDIM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/epic_photogasm/run.sh \
    --prompt 'a kingfisher on a mossy branch, telephoto lens, soft daylight' \
    --seed 42 --output /outputs/kingfisher.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model epic_photogasm
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.

# Epic Diffusion v1.1 on MLU590

[Epic Diffusion v1.1](https://huggingface.co/johnslegers/epic-diffusion-v1.1/tree/4419b359ffa4121c5b19de88756c301988b8f00a)
is a Stable Diffusion text-to-image checkpoint. The runner uses the
[A100 settings](../../../models/epic_diffusion_v1_1/config.json) to generate
512 × 512 images with 50 DPM-Solver++ steps and guidance 7.5.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the text encoder, U-Net and bundled VAE from Hugging Face.
All three run in FP16 on MLU590. The CPU generates the initial noise from the seed.

```sh
MLU_CARD=0 tianyi/platforms/MLU_590/epic_diffusion_v1_1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for each of
the first 100 prompts with seeds 42–141. The CPU detector scores 80 single-object
and 20 two-object images. The overall score averages the two category accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model epic_diffusion_v1_1
```

Images and scores go to `outputs/epic_diffusion_v1_1/geneval100-mlu590/`.

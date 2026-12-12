# MergeStove 2.5D on MLU590

[MergeStove 2.5D](https://huggingface.co/LieDeath/MergeStove2.5D/tree/d99c2c327b384ef1f3a7e28d6428a55d986d0d53)
is an anime-style Stable Diffusion checkpoint for noncommercial use.
The first run downloads the mk1/mk2 blend and its VAE from Hugging Face.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

```sh
bash tianyi/platforms/MLU_590/mergestove_2_5d/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/mergestove_2_5d/bench.png
```

MLU590 and A100 share the [two-pass sampler](../../../models/mergestove_2_5d/README.md).
Both FP16 passes use 15 DPM++ SDE Karras steps and guidance 8. The second pass
upsamples the latent by 2× and denoises at strength 0.7 for 1024 × 1024 output.
MLU590 splits large attention queries to limit peak memory.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model mergestove_2_5d
```

[GenEval](../../../../evaluation/geneval/README.md) pairs 100 prompts with seeds
42–141. The CPU detector scores 80 single-object and 20 two-object images.
The final score averages the two category accuracies.

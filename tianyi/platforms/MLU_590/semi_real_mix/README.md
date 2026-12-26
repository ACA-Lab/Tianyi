# SemiRealMix on MLU590

[SemiRealMix](https://huggingface.co/robotjung/SemiRealMix/tree/d968b1ded834616c12db0b857a4c359e72d7a9bc)
is a Stable Diffusion 1.5 checkpoint for semi-realistic portraits.

## Inference

From the repository root, use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the pinned Diffusers components from Hugging Face, including the VAE.

```sh
bash tianyi/platforms/MLU_590/semi_real_mix/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/semi_real_mix/bench.png
```

The [A100 settings](../../../models/semi_real_mix/config.json) use 50 PNDM steps
and guidance 7.5 for a 512 × 512 image. A CPU generator supplies the initial noise.
The model runs in FP16 on MLU590.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model semi_real_mix
```

[GenEval](../../../../evaluation/geneval/README.md) pairs the first 100 prompts
with seeds 42–141. The CPU detector scores 80 single-object and 20 two-object
images. The final score averages the two category accuracies.

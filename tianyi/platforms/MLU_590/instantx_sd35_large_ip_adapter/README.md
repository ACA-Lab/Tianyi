# InstantX SD3.5 Large IP-Adapter on MLU590

[InstantX](https://huggingface.co/InstantX/SD3.5-Large-IP-Adapter/tree/1f5bb12aad717097f1d0ae884ec6c9394f775045) guides SD3.5 Large with features from a reference image. The launcher uses the author's `assets/1.jpg` for every prompt. The [A100 configuration](../../../models/instantx_sd35_large_ip_adapter/config.json) pins the base model on ModelScope and the adapter and SigLIP encoder on Hugging Face.

## Inference

The first run downloads the weights and reference image. Both platforms use BF16, 24 steps at 768 × 768, guidance 5 and adapter scale 0.5. The MLU adapter approximates the initial CUDA noise with Philox.

```sh
bash tianyi/platforms/MLU_590/instantx_sd35_large_ip_adapter/run.sh \
    --prompt 'a photo of a bench' --seed 42 \
    --output /outputs/instantx_sd35_large_ip_adapter/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) measures prompt adherence with the reference held fixed. Across 100 prompts, the CPU scorer counted 74/80 single-object and 11/20 two-object matches. Mean category accuracy was **0.7375** on MLU590 and **0.725** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model instantx_sd35_large_ip_adapter
```

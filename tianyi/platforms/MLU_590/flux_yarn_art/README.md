# FLUX Yarn Art on MLU590

The [Yarn Art LoRA](https://huggingface.co/linoyts/yarn_art_Flux_LoRA/tree/fe3f1bf5585105f4942c822799848b20a0b0cf04) gives FLUX.1-dev images a knitted texture. The launcher downloads the base from ModelScope and the LoRA from Hugging Face. Both platforms use [512 × 512 images, 20 steps and guidance 3.5](../../../models/flux_yarn_art/config.json).

## Inference

For a new cache, run these commands once on an A100 with PyTorch 2.6.0+cu124. Share `$HF_HOME/tianyi` with the MLU host. The tables reproduce CUDA initial noise and T5 arithmetic.

```sh
python3 -m scripts.build_mlu590_sincos
python3 tianyi/platforms/MLU_590/ernie_image_q4_k_m/tables.py
```

The CPU runs the T5 blocks and computes rotary positions. The MLU runs the token embedding, denoising and image decoding in BF16.

```sh
bash tianyi/platforms/MLU_590/flux_yarn_art/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_yarn_art/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and seeds 42–141. The CPU scorer averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_yarn_art
```

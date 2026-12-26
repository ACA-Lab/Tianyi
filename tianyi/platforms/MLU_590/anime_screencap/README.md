# AnimeScreencap on MLU590

[AnimeScreencap](https://huggingface.co/Conflictx/AnimeScreencap/tree/f1ed3fc0b434e336ae97b8e685511b76a93d8041) adds a learned token to [Stable Diffusion 2.1](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1/files?Revision=e68d85a790bc000dc42b89ba6a826ac132982e21). The launcher downloads the embedding and base model on first use. Include `AnimeScreenCap` in the prompt to request the anime style.

## Inference

Both platforms use the [same settings](../../../models/anime_screencap/config.json) for 512 × 512 images, FP16 weights, 50 DDIM steps, guidance 7.5 and CPU noise. On MLU590 the CPU also handles CLIP, the first residual block and the timestep and text projections. The MLU runs the remaining UNet blocks and the VAE.

If the shared cache is empty, run these commands once on an A100 with PyTorch 2.6.0+cu124. Share `$HF_HOME/tianyi/a100-ernie/{positive,exp2,rsqrt}.bin` and `$HF_HOME/tianyi/a100-fp16/gelu.bin` with the MLU host.

```sh
python3 -m tianyi.platforms.MLU_590.ernie_image_q4_k_m.tables
python3 -m tianyi.platforms.MLU_590.kohaku_xl_epsilon.tables
```

From the repository root on the MLU host, run

```sh
bash tianyi/platforms/MLU_590/anime_screencap/run.sh \
    --prompt 'AnimeScreenCap, a riverside town at dusk' --output /outputs/anime_screencap/town.png
```

## GenEval

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model anime_screencap
```

Both platforms used the first 100 [GenEval](../../../../evaluation/geneval) prompts verbatim, without the trigger token, and seeds 42–141. The CPU evaluator measures prompt adherence. It gives equal weight to the single-object and two-object success rates. MLU590 scored **0.525** and A100 scored **0.54375**.

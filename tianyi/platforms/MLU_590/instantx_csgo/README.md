# InstantX CSGO on MLU590

[CSGO](https://github.com/instantX-research/CSGO/tree/fefec09cf680d9796b92a64282ceb12501b9f977) transfers the style of a reference image to a scene described by a prompt. This example uses the [4/32 adapter](https://huggingface.co/InstantX/CSGO/tree/e45bee79a03704a0a210551fde2d1d84c0007dd2) and its trained ControlNet. The launcher downloads SDXL from ModelScope and the remaining weights from Hugging Face.

## Inference

For a new cache, run these commands once on an A100 with PyTorch 2.6.0+cu124 and share `$HF_HOME/tianyi` with the MLU host. They build the tables for initial noise, GELU and LayerNorm.

```sh
python3 -m scripts.build_mlu590_sincos
python3 -m tianyi.platforms.MLU_590.kohaku_xl_epsilon.tables
```

Put a style image in `outputs/style.png`. The [shared configuration](../../../models/instantx_csgo/config.json) uses a black content image, 1024 × 1024 output, 50 Euler steps and guidance 10.

```sh
bash tianyi/platforms/MLU_590/instantx_csgo/run.sh --image /outputs/style.png \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the author's `img_1.png` for all 100 prompts, with seeds 42–141. The CPU scorer measures prompt adherence with that style held fixed.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model instantx_csgo
```

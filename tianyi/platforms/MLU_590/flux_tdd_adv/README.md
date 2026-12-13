# FLUX TDD-ADV on MLU590

[TDD-ADV](https://huggingface.co/RED-AIGC/TDD) is a distilled LoRA for FLUX.1-dev. It generates a 1024 × 1024 image in eight FlowMatch Euler steps. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) and [the adapter](https://modelscope.cn/models/RED-AIGC/TDD) from ModelScope.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root. The pipeline fuses the adapter at scale 0.125 and uses guidance 2.0. Each component runs in BF16 on the MLU and returns to host memory when idle.

```sh
bash tianyi/platforms/MLU_590/flux_tdd_adv/run.sh \
    --prompt 'A red fox by a mountain lake at sunrise' --seed 42 --output /outputs/tdd.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) uses the first 100 prompts and seeds 42–141. The two platforms share the [sampling settings](../../../models/flux_tdd_adv/config.json) and draw the initial noise on CPU. The command generates and scores the images on MLU590.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_tdd_adv
```

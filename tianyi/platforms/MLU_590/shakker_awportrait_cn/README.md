# AWPortraitCN on MLU590

AWPortraitCN is a portrait LoRA for FLUX.1-dev. The MLU590 pipeline loads the adapter at scale 1.0, keeps the T5 encoder and VAE in FP32, and casts conditioning to FP16 at the transformer input. [Base checkpoint](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [Adapter](https://huggingface.co/Shakker-Labs/AWPortraitCN/tree/40c43f831e0c8c535b4d2bf798e246c4d2efb9c9)

## Inference

The shared image downloads the pinned weights on first use. The archived MLU run used 1024 × 1024 images, 28 FlowMatch Euler steps, guidance 3.5, and a CPU noise generator.

```sh
bash tianyi/platforms/MLU_590/shakker_awportrait_cn/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/shakker_awportrait_cn/bench.png
```

## Evaluation

GenEval generates images for the first 100 prompts on MLU590 and scores them on CPU. The archived score was **0.8375**, with 78/80 single-object and 14/20 two-object images correct.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_awportrait_cn
```

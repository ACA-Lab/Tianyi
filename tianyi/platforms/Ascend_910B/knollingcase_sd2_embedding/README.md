# Knollingcase SD 2.0 Embedding on Ascend 910B

Use `kc16` to apply the [Knollingcase v4 embedding](https://huggingface.co/ProGamerGov/knollingcase-embeddings-sd-v2-0/tree/12b0372a2bf03ce4388b5544cc3555b0f974781b) to [Stable Diffusion 2.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2/files?Revision=10c1b4bed6a95ccc82f3710e71e072b1bdf54643).

```bash
tianyi/platforms/Ascend_910B/knollingcase_sd2_embedding/run.sh \
  --prompt 'a model train in a display case, kc16' --seed 42 --output /outputs/knollingcase_sd2_embedding/train.png
python3 -m evaluation.geneval.evaluate_ascend910b --model knollingcase_sd2_embedding
```

[GenEval](../../../../evaluation/geneval/) uses the first 100 prompts without adding `kc16`. The 910B run decoded images in FP16. The [A100 loader](../../../models/knollingcase_sd2_embedding/infer.py) uses FP32 for decoding.

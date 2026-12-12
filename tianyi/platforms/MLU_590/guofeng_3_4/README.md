# GuoFeng 3.4 on MLU590

[GuoFeng 3.4](https://huggingface.co/xiaolxl/GuoFeng3/tree/9d5b9ff2e31660ec58bfb552468aca42faabe12d)
is an SD 1.5 checkpoint for Chinese-style illustrations and portraits. Both
platforms use the same [sampling settings](../../../models/guofeng_3_4/config.json)
and the VAE bundled with the checkpoint. The text encoder and U-Net run in
FP16. The VAE decodes in FP32.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the checkpoint and SD 1.5 configuration from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/guofeng_3_4/run.sh \
  --prompt 'a pavilion by a mountain lake at sunrise' --seed 42 --output /outputs/guofeng.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and CPU seeds 42–141. Each image uses 50 DDIM steps at 1024 × 1024 with
guidance 5.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model guofeng_3_4
```

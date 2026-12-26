# Playground v2.5 on MetaX C500

[Playground v2.5](https://huggingface.co/playgroundai/playground-v2.5-1024px-aesthetic/tree/1e032f13f2fe6db2dc49947dbdbd196e753de573)
generates 1024 × 1024 images from text. The C500 launcher reuses the
[A100 pipeline and settings](../../../models/playground_v2_5/config.json).
It uses 50 DPM++ 2M Karras steps and guidance 3. The pipeline loads the
FP16 weights and decodes the final latents in FP32.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) and run from
the repository root. The first run downloads the model from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/playground_v2_5/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/playground_v2_5/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts with device seeds 42–141 and scores the generated images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model playground_v2_5
```

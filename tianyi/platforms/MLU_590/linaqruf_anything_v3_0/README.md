# Anything v3.0 (Linaqruf) on MLU590

Anything v3.0 generates anime-style images from text.
The checkpoint uses a separate CLIP text encoder and tokenizer.
The MLU runs the text encoder, UNet and VAE in FP16. The
[A100 settings](../../../models/linaqruf_anything_v3_0/config.json) specify
20 PNDM steps and guidance 7.5. The CPU uses Philox to approximate
the initial CUDA noise for each seed.

## Inference

Run from the repository root. The first run downloads the
[weights](https://huggingface.co/admruul/anything-v3.0/tree/6ee5f26c14519bfe3d75e42694ed9e777b7ad7e1) from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/linaqruf_anything_v3_0/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/linaqruf_anything_v3_0/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model linaqruf_anything_v3_0
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds 42–141.
The CPU evaluator averages the single-object and two-object accuracies.
Both platforms scored **0.66875**.

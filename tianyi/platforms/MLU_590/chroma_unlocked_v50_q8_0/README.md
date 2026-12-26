# Chroma Unlocked v50 Q8_0 on MLU590

[Chroma Unlocked](https://huggingface.co/silveroxides/Chroma-GGUF)
is a text-to-image model stored in Q8_0 GGUF format. The
[ComfyUI workflow](../../../models/chroma_unlocked_v50_q8_0/workflow.json)
uses 50 DPM++ 2M steps with the simple scheduler and CFG 7.5. The MLU
computes the linear projections in FP16 after dequantization.

## Inference

From the repository root, use the [MLU590 image](../../../../dockerfiles/README.md).
The launcher downloads the GGUF file and the
[T5 encoder and VAE](https://huggingface.co/SG161222/SPARK.Chroma_preview).
The output is 512 × 512.

```bash
bash tianyi/platforms/MLU_590/chroma_unlocked_v50_q8_0/run.sh \
    --prompt 'a photograph of a lighthouse at sunset' --seed 42 --output /outputs/chroma.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for
each of the first 100 prompts with seeds 42–141. The MLU scores the images.
The detector allows TF32 for convolutions only, matching the A100 scorer.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model chroma_unlocked_v50_q8_0
```

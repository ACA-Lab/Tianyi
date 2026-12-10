# SPARK Chroma Preview on MLU590

SPARK Chroma Preview is a Chroma text-to-image checkpoint. The MLU590 runner uses the A100 workflow with 1152 × 896 output, 40 DPM++ 2M steps, the simple schedule and CFG 4. The text encoder, VAE and diffusion weights download from the pinned Hugging Face release. [Checkpoint and workflow](../../../models/spark_chroma_preview/README.md)

```sh
bash tianyi/platforms/MLU_590/spark_chroma_preview/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/spark_chroma.png
```

The archived MLU590 run scored **0.925** over 100 GenEval prompts. [Evaluation protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model spark_chroma_preview
```

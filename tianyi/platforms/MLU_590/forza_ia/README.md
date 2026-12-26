# Forza-ia on MLU590

Forza-ia generates 64 × 64 drawings from 128-dimensional Gaussian latents.
The FP32 decoder runs on MLU590 and loads its checkpoint from Hugging Face.
[Checkpoint](https://huggingface.co/Finisha-LLM/Forza-ia/tree/6dfe0097ea035267179b49bbe558488554f94cd6)

## Inference

```sh
bash tianyi/platforms/MLU_590/forza_ia/run.sh --seed 42 --output /outputs/drawing.png
```

## Evaluation

```sh
python3 evaluation/child_drawing_hog/evaluate_MLU590.py --model forza_ia
```

The benchmark compares 100 generated drawings with 100 reference drawings
using the same HOG-based FID and KID as the A100 evaluator.
[Evaluation protocol](../../../../evaluation/child_drawing_hog/README.md)

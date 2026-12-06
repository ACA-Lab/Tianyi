# Pig Encoder on MLU590

Pig Encoder is a T5 text encoder for diffusion conditioning. It uses the same Q4_0 GGUF weights and SD3 loader as A100. The launcher averages the token embeddings and saves the result as a NumPy array. [Weights](https://huggingface.co/calcuis/pig-encoder/tree/9a815b07068e86aba6f4fbf5f8913b544f64907a)

## Inference

Run from the repository root with the shared MLU590 image.

```sh
bash tianyi/platforms/MLU_590/pig_encoder/run.sh --text 'A horse standing in a field' --output /outputs/embedding.npy
```

## Evaluation

The evaluation compares embedding cosine similarities with the human scores for all 1,500 GLUE STS-B validation pairs. The archived MLU590 Spearman correlation was **0.2579244**. [Dataset and scoring](../../../../evaluation/glue_stsb/README.md)

```sh
python3 evaluation/glue_stsb/evaluate_MLU590.py --model pig_encoder
```

# PVC v2 on MLU590

[PVC v2](https://huggingface.co/p1atdev/pvc/tree/4b8b034003f1bce987c1865e3010bf6eefcf7d1a) is a Waifu Diffusion fine-tune for images of collectible figurines. The FP16 pipeline uses 20 DPM++ 2M Karras steps and guidance 7.

## Inference

The first run downloads the weights from Hugging Face. Run from the repository root to generate a 512 × 512 image.

```sh
bash tianyi/platforms/MLU_590/pvc/run.sh --prompt 'An anime figurine wearing a blue cape' --seed 42 --output /outputs/example.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses all 553 prompts and CPU seeds 42–594. The score averages the accuracies of the six categories.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model pvc --full
```

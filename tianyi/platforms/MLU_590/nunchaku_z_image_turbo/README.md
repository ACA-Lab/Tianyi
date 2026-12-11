# Nunchaku Z-Image-Turbo INT4 R128 on MLU590

This is the rank-128 INT4 version of Z-Image-Turbo. The MLU adapter keeps the model's two refiner stages and uses the packed INT4 weights with dynamic activation quantization. Both platform entries use 768 × 768 images, eight steps and guidance 0. The launcher uses the shared MLU590 image and downloads the pinned [transformer](https://huggingface.co/nunchaku-ai/nunchaku-z-image-turbo/tree/ca6bac69c3b0b2bdd31ca5196bf87c5f2a9eaedf) and [base components](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/nunchaku_z_image_turbo/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

GenEval scored **0.950** on MLU590 and **0.925** in the A100 rerun with the same pinned base. The MLU590 entry generates 100 images and scores them with the CPU detector. [Sampling settings](../../../models/nunchaku_z_image_turbo/config.json) · [GenEval protocol](../../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model nunchaku_z_image_turbo
```

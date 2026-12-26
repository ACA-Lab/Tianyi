# IterComp on MLU590

[IterComp](https://huggingface.co/comin/IterComp/tree/f584ce55ec0b98fd07968ce3d1291f26d4f9f076) is an SDXL model trained for prompts that specify object attributes and relationships. The launcher downloads the pinned FP16 components from Hugging Face and uses the A100 sampling settings of 512 × 512, 50 Euler steps, guidance 7.5 and CPU-seeded noise. The MLU590 adapter reproduces the PyTorch 2.6 CUDA GroupNorm rounding used in FP16 layers.

## Inference

```sh
bash tianyi/platforms/MLU_590/itercomp/run.sh --prompt 'a photo of a green cup to the left of a blue vase' --seed 42 --output /outputs/itercomp.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model itercomp
```

Both platforms scored 0.80000 on the 100-prompt GenEval run with the shared CPU detector.

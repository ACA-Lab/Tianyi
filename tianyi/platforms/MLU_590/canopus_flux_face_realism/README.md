# Canopus FaceRealism on MLU590

Canopus FaceRealism is a LoRA for realistic faces on FLUX.1-dev. The launcher adds the adapter's `Realism,` prefix and generates 1024 × 1024 images in BF16 with 50 denoising steps and guidance 3.5. It downloads the pinned base and [author adapter](https://huggingface.co/prithivMLmods/Canopus-LoRA-Flux-FaceRealism/tree/4eda8ba56ceaac22dee09ceb07aa5cb224d0f379). The runtime moves whole components from host memory to the card as each stage needs them.

```sh
bash tianyi/platforms/MLU_590/canopus_flux_face_realism/run.sh --prompt 'A portrait in soft window light' --seed 42 --output /outputs/canopus.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model canopus_flux_face_realism
```

Evaluation generates images for the 100 fixed prompts and scores them with the shared CPU [GenEval runner](../../../../evaluation/geneval/README.md).

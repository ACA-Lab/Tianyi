# JujoHotaru Comic 1 on MLU590

Comic 1 is a Stable Diffusion 1.5 LoRA for drawing eyes in a manga style. The launcher downloads the pinned SD 1.5 base and the [author's Comic 1 weights](https://huggingface.co/JujoHotaru/lora/tree/43dc6309b7d79357b80f72c37a38f7be6d557415). Inference uses 512 × 512 images, PNDM with 50 requested steps, guidance 7.5 and FP32 VAE decoding. The MLU UNet keeps the FP16 GroupNorm rounding used in the passing run.

```sh
bash tianyi/platforms/MLU_590/jujohotaru_comic_eye/run.sh --prompt 'A comic portrait with expressive eyes' --seed 42 --output /outputs/comic_eye.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model jujohotaru_comic_eye
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images and scores them on CPU. The archived MLU590 score was 0.65625.

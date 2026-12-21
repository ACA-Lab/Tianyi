# Realistic Vision V2.0 on MLU590

[Realistic Vision V2.0](https://huggingface.co/SG161222/Realistic_Vision_V2.0/tree/aaa388343c7f35f6416eea9d29574a4d1ad59817) is a Stable Diffusion model for photorealistic text-to-image generation. The launcher downloads the pinned checkpoint from Hugging Face, including its VAE.

## Inference

Run the FP16 pipeline on one MLU590. The example uses the checkpoint’s PNDM scheduler, 25 steps and guidance 7.5 at 512 × 512.

```bash
bash tianyi/platforms/MLU_590/realistic_vision_v2_0/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/realistic_vision_v2_0/bench.png
```

## GenEval

The evaluator uses the first 100 prompts and seeds 42–141. Images are generated on MLU590 and scored on CPU in the same Docker image. The [GenEval](../../../../evaluation/geneval/README.md) score was **0.76250** on MLU590 and **0.73750** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model realistic_vision_v2_0
```

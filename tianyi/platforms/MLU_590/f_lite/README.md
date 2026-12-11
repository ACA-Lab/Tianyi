# F-Lite on MLU590

F-Lite is a text-to-image diffusion transformer from Freepik and fal. The launcher downloads the [pinned checkpoint](https://huggingface.co/Freepik/F-Lite/tree/eea9761f32a09bad70d9caf103328bedb0dd3a29). The GenEval run used 512 × 512 images, 50 steps, guidance 7.5 and seeded CPU noise. Inference uses an FP16 DiT and VAE, with the T5 output projections kept in FP32.

```sh
tianyi/platforms/MLU_590/f_lite/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model f_lite
```

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts on CPU. The archived scores were 0.73125 on A100 and 0.75625 on MLU590.

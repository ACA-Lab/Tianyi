# Bonsai Image Ternary 4B on Ascend 910B

The runner unpacks [PrismML’s 2-bit transformer and 4-bit text encoder](https://huggingface.co/prism-ml/bonsai-image-ternary-4B-gemlite-2bit) to FP16. It uses [PrismML’s sampler](https://github.com/PrismML-Eng/image-studio/tree/31b02171634c16b5da0eec6aea075e7489d5fb39/backend_gpu) for four Euler steps at 1024 × 1024.

```bash
bash tianyi/platforms/Ascend_910B/bonsai_image_ternary_4b_gemlite/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate_ascend910b --model bonsai_image_ternary_4b_gemlite
```

The first 100 [GenEval](../../../../evaluation/geneval/) prompts scored **0.86875** on 910B and **0.84375** on A100.

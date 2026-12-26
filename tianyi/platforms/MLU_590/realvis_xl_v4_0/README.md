# RealVisXL v4.0 on MLU590

RealVisXL v4.0 is an SDXL checkpoint for photorealistic image generation. The launcher downloads the pinned weights and uses the A100 GenEval settings of 1024 × 1024, FP32, 25 Euler ancestral steps and guidance 7. The MLU runner uses a Philox approximation for the A100 initial and scheduler noise. [Checkpoint](https://huggingface.co/SG161222/RealVisXL_V4.0/tree/26dfe44930964cd70d0a817b6d1cc945c130e38d)

## Inference

```sh
tianyi/platforms/MLU_590/realvis_xl_v4_0/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model realvis_xl_v4_0
```

After aligning TF32 settings, GenEval scored 0.87500 on both platforms with 100 prompts.

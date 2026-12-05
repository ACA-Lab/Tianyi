# Realistic Vision V2.0 (M001809)

The [pinned checkpoint](https://huggingface.co/SG161222/Realistic_Vision_V2.0/tree/aaa388343c7f35f6416eea9d29574a4d1ad59817) runs in FP16 at 512 × 512 with 25 PNDM steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/realistic_vision_v2_0/run.sh --prompt 'a photo of a bench' --output /outputs/realistic-vision.png
python3 evaluation/geneval/evaluate_MLU590.py --model realistic_vision_v2_0
```

The archived MLU590 GenEval100 score was **0.76250**. The evaluation uses the first 100 official prompts and seeds 42–141.

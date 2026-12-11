# EimisSemiRealistic v1.0 on MLU590

EimisSemiRealistic is a Stable Diffusion 1.5 checkpoint for semi-realistic illustrations. Inference downloads the pinned checkpoint, CLIP encoder and tokenizer. It uses the A100 GenEval settings of 512 × 512, FP16, 20 PNDM steps and guidance 7.5. The MLU runner uses a Philox approximation for the A100 initial noise. [Checkpoint](https://huggingface.co/eimiss/EimisSemiRealistic/tree/843b45bf38c9fb56a402fc2b6843a79feb8b2a8a)

## Inference

```sh
tianyi/platforms/MLU_590/eimis_semi_realistic/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model eimis_semi_realistic
```

The 100-prompt GenEval run scored 0.68125 on A100 and 0.67500 on MLU590.

# El Zipang on MLU590

El Zipang is a Stable Diffusion 1.5 checkpoint for photorealistic images. The launcher uses the same checkpoint and sampler as the A100 example. The U-Net runs in FP16 and the VAE decodes in FP32. GenEval uses 512 × 512 images, 50 DDIM steps and guidance 7.5. [Checkpoint](https://huggingface.co/deadman44/SD_Photoreal_Merged_Models/tree/404c2b825a9e054aee9b46af636bd8eb706996f1)

## Inference

```sh
tianyi/platforms/MLU_590/el_zipang/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model el_zipang
```

On the same 100 GenEval prompts, MLU590 scored 0.825 and A100 scored 0.800.

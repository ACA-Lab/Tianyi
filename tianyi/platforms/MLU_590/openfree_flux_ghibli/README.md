# FLUX ChatGPT Ghibli LoRA on MLU590

This FLUX.1-dev adapter generates Ghibli-style illustrations. Inference uses BF16, 512 × 512 images, 20 steps, guidance 3.5 and a 256-token T5 limit. Diffusers moves one model component at a time from host memory to the MLU for inference. The launcher fetches the pinned FLUX.1-dev checkpoint and [author adapter](https://huggingface.co/openfree/flux-chatgpt-ghibli-lora/tree/d8fefd8ded98d3c1eabf8207caa81980c7cd9a31).

```sh
bash tianyi/platforms/MLU_590/openfree_flux_ghibli/run.sh --prompt 'A young mechanic in a floating workshop' --seed 42 --output /outputs/ghibli.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_ghibli
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images and scores them on CPU. The archived MLU590 run scored 0.775.

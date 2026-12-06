# AmbientMix on MLU590

AmbientMix generates anime illustrations from text. MLU590 uses the same OrangeMix VAE, prompt embeddings and [author preset](https://huggingface.co/OedoSoldier/ambientmix/tree/5d9b3c9b7e015133f37666e9ab516be16a3b3681) as A100. It generates at 512 × 768, upscales 2.5× with 4x-UltraSharp and then refines the result at 0.5 denoise.

```sh
bash tianyi/platforms/MLU_590/ambientmix/run.sh --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ambientmix
```

The shared image downloads the published checkpoint and auxiliary weights. The same 100 GenEval prompts yielded 0.7125 on MLU590. [Evaluation](../../../../evaluation/geneval/README.md)

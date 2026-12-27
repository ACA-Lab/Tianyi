# Forza-ia on Ascend 910B

The runner downloads the [Forza-ia decoder](https://huggingface.co/Finisha-LLM/Forza-ia) and draws a 64 × 64 image from a 128-dimensional latent.

```bash
bash tianyi/platforms/Ascend_910B/forza_ia/run.sh --seed 42 --output /outputs/drawing.png
```

Compare 100 drawings with the [Drawing Explorer references](https://github.com/vislearnlab/drawing-explorer) using HOG features, Fréchet distance and polynomial KID.

```bash
bash tianyi/platforms/Ascend_910B/forza_ia/run.sh --evaluate --output /outputs/forza_ia
```

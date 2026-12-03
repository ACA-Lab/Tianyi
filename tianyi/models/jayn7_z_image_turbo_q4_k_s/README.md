# Z-Image-Turbo Q4_K_S

Use the publisher’s Q4_K_S transformer with the official Z-Image-Turbo text encoder and VAE. The archived Diffusers run used one A100 with BF16 compute and model CPU offload, 1024 × 1024 pixels, nine steps, guidance 0 and a CUDA generator. [Published weights](https://huggingface.co/jayn7/Z-Image-Turbo-GGUF/tree/6e2dff8e3abd78051c1211fb5833a03818a2f3cc) · [Sampling settings](config.json)

```sh
bash tianyi/models/jayn7_z_image_turbo_q4_k_s/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/jayn7_z_image_turbo_q4_k_s/bench.png
```

GenEval accepted 80/80 single-object and 18/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.95**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model jayn7_z_image_turbo_q4_k_s
```

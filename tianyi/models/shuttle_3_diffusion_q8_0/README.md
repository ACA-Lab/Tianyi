# Shuttle 3 Diffusion Q8_0

Generate on one A100 using the publisher’s Q8_0 transformer, BF16 computation, and its Shuttle 3 text encoders, VAE and scheduler. The components use model CPU offload. The archived run used 1024 × 1024 images, 4 steps, guidance 3.5 and a CPU generator. [Q8_0 checkpoint](https://huggingface.co/shuttleai/shuttle-3-diffusion-GGUF/tree/225489fe7b8c61352ecffa51cf2b8a002011efb8) · [Base components](https://huggingface.co/shuttleai/shuttle-3-diffusion/tree/7b614c4766aa486b7a1af9234cfce94255b1623b) · [Configuration](config.json)

```sh
bash tianyi/models/shuttle_3_diffusion_q8_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shuttle_3_diffusion_q8_0/bench.png
```

GenEval accepted 79/80 single-object images and 14/20 two-object images. Mean category accuracy was **0.84375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shuttle_3_diffusion_q8_0
```

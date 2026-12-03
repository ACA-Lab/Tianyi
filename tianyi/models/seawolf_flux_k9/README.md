# Seawolf K9 FLUX.1 LoRA

The A100 run attached the K9 adapter to FLUX.1-dev and used FP16 denoising with FP32 VAE decoding on one card. It generated 1024 × 1024 images in 28 FlowMatch Euler steps with guidance 3.5 and a CPU noise generator. [Adapter](https://huggingface.co/seawolf2357/flux-lora-military-artillery-k9/tree/e0697018338236296713f268ec55d7d4c737661b) · [Base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

```sh
bash tianyi/models/seawolf_flux_k9/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/seawolf_flux_k9/bench.png
python3 evaluation/geneval/evaluate.py --model seawolf_flux_k9
```

GenEval accepted 77 of 80 single-object images and 14 of 20 two-object images. The category mean was **0.83125**. [Evaluation](../../../evaluation/geneval)

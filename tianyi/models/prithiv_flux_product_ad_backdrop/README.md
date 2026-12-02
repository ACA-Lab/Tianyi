# FLUX Product Ad Backdrop LoRA

Apply the Product Ad Backdrop LoRA to FLUX.1-dev on one A100. The archived settings used FP16 on the GPU with FP32 VAE decoding, 1024 × 1024 pixels, 28 steps and a 512-token T5 limit. Guidance was 3.5 with a CPU generator. [Adapter](https://huggingface.co/prithivMLmods/Flux-Product-Ad-Backdrop/tree/028ca04740642eb5f844323f7ee8070a428e4ee9) · [Sampling settings](config.json)

```sh
bash tianyi/models/prithiv_flux_product_ad_backdrop/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/prithiv_flux_product_ad_backdrop/bench.png
```

GenEval accepted 80/80 single-object images and 19/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.975**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model prithiv_flux_product_ad_backdrop
```

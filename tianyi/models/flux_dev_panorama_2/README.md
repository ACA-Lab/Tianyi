# FLUX Dev Panorama LoRA 2

Apply the adapter to FLUX.1-dev in FP16 on the GPU on one A100. The archived run used 512 × 512 pixels, 50 steps, guidance 7.5 and a CPU generator. [Adapter](https://huggingface.co/jbilcke-hf/flux-dev-panorama-lora-2/tree/feb46ba450f16bcd8ea308e238e2201d980fedc1) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_dev_panorama_2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_dev_panorama_2/bench.png
```

The official detector accepted 78/80 single-object and 14/20 two-object images. The mean category accuracy for the archived 100 prompts was **0.8375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_dev_panorama_2
```

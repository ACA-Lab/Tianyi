# FLUX Dev2Pro Single

Use the publisher’s `flux1-dev2pro.safetensors` with the FLUX.1-dev text encoders and VAE on one A100. The archived run generated 1024 × 1024 images in FP16 on the GPU with FP32 VAE decoding, using 28 steps, guidance 3.5 and a CPU generator. [Transformer](https://huggingface.co/bdsqlsz/flux1-dev2pro-single/tree/15b14feb83e3359bfc15b0a8b4286875df2aaa6b) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_dev2pro_single/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_dev2pro_single/bench.png
```

GenEval accepted 70/80 single-object and 10/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.6875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_dev2pro_single
```

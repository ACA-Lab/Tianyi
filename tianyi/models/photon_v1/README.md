# Photon v1

Generate one image on an A100.

```sh
bash tianyi/models/photon_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/photon_v1/bench.png
```

The archived run loaded `photon_v1.safetensors` with the SD 1.5 YAML and a separate CLIP text encoder and tokenizer. The bundled VAE, text encoder and UNet ran in FP16. It generated 512 × 512 images using 20 Euler discrete steps, guidance 7.5 and a seeded CUDA generator. [Model checkpoint](https://huggingface.co/digiplay/Photon_v1/tree/2a69e441dec59606d4e092a6791d78399c555451) · [Inference settings](config.json)

Generate and score all 100 GenEval prompts.

```sh
python3 evaluation/geneval/evaluate.py --model photon_v1
```

The archived run scored 78/80 for single objects and 11/20 for two objects. The mean category accuracy is **0.7625**. [GenEval protocol](../../../evaluation/geneval/README.md)

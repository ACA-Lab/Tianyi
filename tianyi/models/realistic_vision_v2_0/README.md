# Realistic Vision v2.0

Generate a single image on an A100.

```sh
bash tianyi/models/realistic_vision_v2_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/realistic_vision_v2_0/bench.png
```

The archived run loaded the published Diffusers components, including the bundled VAE, in FP16. It used the PNDM scheduler, 25 steps, guidance scale 7.5 and a CUDA generator for 512 × 512 images. [Published model](https://huggingface.co/SG161222/Realistic_Vision_V2.0/tree/aaa388343c7f35f6416eea9d29574a4d1ad59817) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model realistic_vision_v2_0
```

The archived results give 78/80 correct single-object prompts and 10/20 correct two-object prompts. The mean of the two category accuracies is **0.7375**. [GenEval protocol](../../../evaluation/geneval/README.md)

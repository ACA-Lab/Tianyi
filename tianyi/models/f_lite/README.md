# F-Lite

The archived A100 run used the F-Lite DiT, T5 encoder and VAE in FP16 with model CPU offload and VAE slicing and tiling. It generated 512 × 512 images with 50 steps, guidance scale 7.5 and a seeded CPU generator. [Model release](https://huggingface.co/Freepik/F-Lite/tree/eea9761f32a09bad70d9caf103328bedb0dd3a29) · [F-Lite implementation and license](https://github.com/fal-ai/f-lite/tree/85f047172026257405da72a45b881dc59053bbf7) · [Generation settings](config.json)

```bash
bash tianyi/models/f_lite/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/f_lite/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.73125**, with 69 of 80 single-object prompts and 12 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model f_lite
```

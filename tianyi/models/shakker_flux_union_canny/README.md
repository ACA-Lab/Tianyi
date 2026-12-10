# Shakker Labs FLUX.1-dev Union Pro Canny

Generate a 512 × 512 image from a photograph and a prompt on one A100. The launcher downloads the pinned [ControlNet and model license](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro/tree/b8f5aa82147723080efc9221f4fa5cc030dd38c4) and [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files).

Example input · [bench.jpg](bench.jpg)

```bash
bash tianyi/models/shakker_flux_union_canny/run.sh --image /workspace/tianyi/models/shakker_flux_union_canny/bench.jpg --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The BF16 pipeline uses Canny mode 0, thresholds 100 and 200, and a seeded CPU generator. See [generation settings](config.json) for the recorded sampling parameters.

```bash
python3 evaluation/geneval/evaluate.py --model shakker_flux_union_canny
```

The [fixed COCO references](../../../evaluation/geneval/coco_val2014.jsonl) supply the edge conditions for all 100 prompts. The archived score was **0.35625**, with 53/80 single-object and 1/20 two-object samples accepted. The scorer measures object-level prompt alignment with those edge conditions. The archived run used sequential CPU offload for positions 0, 1, 50 and 51, and model CPU offload for the other positions.

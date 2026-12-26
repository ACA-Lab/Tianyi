# XLabs FLUX ControlNet HED v3 on MLU590

[HED v3](https://huggingface.co/XLabs-AI/flux-controlnet-hed-v3/tree/d1f0a6313e162212e8e9271ff41ebaa1d42f49f7) guides FLUX.1-dev with the edges of a reference photograph. The [shared sampler](../../../models/xlabs_flux_controlnet_hed_v3/config.json) uses 12 steps at 512 × 512, guidance 4, control weight 0.8 and true CFG 3.

## Inference

The first run downloads FLUX.1-dev from ModelScope and the ControlNet and HED weights from Hugging Face. For new photographs the MLU extracts the edges before sampling.

Example input · [bench.jpg](../../../models/xlabs_flux_controlnet_hed_v3/bench.jpg)

```sh
bash tianyi/platforms/MLU_590/xlabs_flux_controlnet_hed_v3/run.sh \
  --image /workspace/tianyi/models/xlabs_flux_controlnet_hed_v3/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

## Evaluation

The reference run used 100 edge maps from [COCO photographs and crops](../../../../evaluation/geneval/coco_val2014.jsonl). To reproduce those inputs, run this once on A100 and share `$HF_HOME/tianyi/xlabs-hed-v3` with the MLU host.

```sh
bash scripts/run_a100.sh a100-cu124-xflux python3 -m evaluation.geneval.prepare_xlabs_hed
```

On MLU590, [GenEval](../../../../evaluation/geneval/README.md) uses the cached edges and seeds 42–141. The CPU scorer counted 65/80 single-object and 7/20 two-object matches. Mean accuracy was **0.58125** on MLU590 and **0.56875** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model xlabs_flux_controlnet_hed_v3
```

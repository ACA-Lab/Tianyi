# Jasper FLUX.1-dev Depth ControlNet on MLU590

[Jasper Depth ControlNet](https://huggingface.co/jasperai/Flux.1-dev-Controlnet-Depth) uses a depth map to preserve the layout of a reference photo while FLUX.1-dev redraws the scene from a prompt. [DPT Hybrid MiDaS](https://huggingface.co/Intel/dpt-hybrid-midas) estimates depth from the input photo.

## Inference

Prepare the [shared A100 sine and cosine tables](../chronoedit_14b/README.md#inference) once. The VAE and sampler use consecutive noise draws from the same seed. The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the two conditioning models from Hugging Face.

Example input · [bench.jpg](../../../models/jasper_flux_controlnet_depth/bench.jpg)

```sh
bash tianyi/platforms/MLU_590/jasper_flux_controlnet_depth/run.sh \
  --image /workspace/tianyi/models/jasper_flux_controlnet_depth/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

## Evaluation

Each sample uses 28 steps at 512 × 512, guidance 3.5 and control strength 0.6.
GenEval uses [100 COCO references](../../../../evaluation/geneval/coco_val2014_553.jsonl) with seeds 42–141.
On A100, use the `MLU_590` branch to generate the depth maps once. Share `$HF_HOME/tianyi/midas-dpt` with the MLU host.

```bash
bash scripts/run_a100.sh a100-cu124-py310 python3 -m evaluation.geneval.prepare_midas --model jasper_flux_controlnet_depth
```

Run on MLU590 with the same cache.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model jasper_flux_controlnet_depth
```

Add `--full` to both commands to evaluate all 553 prompts.

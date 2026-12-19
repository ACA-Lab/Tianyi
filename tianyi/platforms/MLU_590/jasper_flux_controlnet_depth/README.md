# Jasper FLUX.1-dev Depth ControlNet on MLU590

[Jasper Depth ControlNet](https://huggingface.co/jasperai/Flux.1-dev-Controlnet-Depth) uses a depth map to preserve the layout of a reference photo while FLUX.1-dev redraws the scene from a prompt. [DPT Hybrid MiDaS](https://huggingface.co/Intel/dpt-hybrid-midas) estimates depth from the input photo.

## Inference

Prepare the [shared A100 sine and cosine tables](../chronoedit_14b/README.md#inference) once. The VAE and sampler use consecutive noise draws from the same seed. The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the two conditioning models from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/jasper_flux_controlnet_depth/run.sh \
  --image /outputs/reference.jpg --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 93 COCO photos and seven composites. To reproduce the benchmark, run the following command once on A100 and share `$HF_HOME/tianyi/midas-dpt` with the MLU host. Skip this step if the depth maps are already cached.

```sh
bash scripts/run_a100.sh a100-cu124-py310 python3 -m evaluation.geneval.prepare_midas
```

Run on MLU590 with the [same settings](../../../models/jasper_flux_controlnet_depth/config.json) as A100. Each prompt uses 20 steps at 512 × 512, guidance 3.5 and control strength 0.6.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model jasper_flux_controlnet_depth
```

The MLU run passed 72 of 80 single-object prompts and 14 of 20 two-object prompts. Mean category accuracy was 0.80000 on MLU590 and 0.80625 on A100.

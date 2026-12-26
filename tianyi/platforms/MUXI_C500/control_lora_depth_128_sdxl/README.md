# SDXL depth Control-LoRA, rank 128, on MetaX C500

[Control-LoRA](https://huggingface.co/stabilityai/control-lora/tree/75590eb0e7868d3d0f1581b5126d487b33c7fdb4)
guides SDXL using the depth of a reference photo.
[DPT Hybrid MiDaS](https://huggingface.co/Intel/dpt-hybrid-midas/tree/11eaf7a1cf4bd70740697dbc216f98980c0aeb03)
estimates depth in FP32 and produces a 512 × 512 map on the selected card.

## Inference

Build the [shared image](../README.md#setup) and set `MUXI_RENDER_DEVICE` to the assigned card. The first run downloads the three
[model components](../../../models/control_lora_depth_128_sdxl/config.json)
from Hugging Face. Place the [shared A100 lookup table](../pyramid_flow_sd3/README.md#inference)
in `outputs/a100-trig.npz` for the 29 Euler ancestral noise draws.

Example input · [bench.jpg](../../../models/control_lora_depth_128_sdxl/bench.jpg)

```sh
bash tianyi/platforms/MUXI_C500/control_lora_depth_128_sdxl/run.sh \
  --image /workspace/tianyi/models/control_lora_depth_128_sdxl/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/control_lora_depth_128_sdxl/bench.png
```

The [A100 workflow](../../../models/control_lora_depth_128_sdxl/workflow.json)
starts from an empty 1024 × 1024 latent and applies depth control at strength
1 throughout sampling. It uses 30 Euler ancestral steps, the normal schedule,
CFG 8 and the negative prompt `black and white`.

## Evaluation

Run [GenEval](../../../../evaluation/geneval/README.md) on the first 100
COCO references with seeds 42–141. Prepare the depth maps on A100 once.

```sh
bash scripts/run_a100.sh a100-cu124-py310 python3 -m evaluation.geneval.prepare_midas_MUXIC500
```

Share `$HF_HOME/tianyi/midas-dpt` with the C500 host and run the evaluation.
For a photo outside the cache, inference estimates depth on C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model control_lora_depth_128_sdxl
```

Results go to `outputs/control_lora_depth_128_sdxl/geneval100_muxic500/`.
Use `--score-only` with the same command to rescore those images.

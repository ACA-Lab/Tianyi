# SDXL depth Control-LoRA, rank 128, on MetaX C500

[Control-LoRA](https://huggingface.co/stabilityai/control-lora/tree/75590eb0e7868d3d0f1581b5126d487b33c7fdb4)
guides SDXL using the depth of a reference photo.
[DPT Hybrid MiDaS](https://huggingface.co/Intel/dpt-hybrid-midas/tree/11eaf7a1cf4bd70740697dbc216f98980c0aeb03)
estimates depth in FP32 and produces a 512 × 512 map on the selected card.

## Inference

Build the [shared image](../whitebox_cartoonizer/README.md#inference), set
`MUXI_RENDER_DEVICE` to the assigned card and put a photo in
`outputs/reference.jpg`. The first run downloads the three
[model components](../../../models/control_lora_depth_128_sdxl/config.json)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/control_lora_depth_128_sdxl/run.sh \
  --image /outputs/reference.jpg --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/control_lora_depth_128_sdxl/bench.png
```

The [A100 workflow](../../../models/control_lora_depth_128_sdxl/workflow.json)
starts from an empty 1024 × 1024 latent and applies depth control at strength
1 throughout sampling. It uses 30 Euler ancestral steps, the normal schedule,
CFG 8 and the negative prompt `black and white`.

## Evaluation

Run [GenEval](../../../../evaluation/geneval/README.md) with the 553 matched
COCO references and seeds 42–594. Each platform computes its own depth maps.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model control_lora_depth_128_sdxl --full
```

Results go to `outputs/control_lora_depth_128_sdxl/geneval553_muxic500/`.
Use `--score-only` with the same command to rescore those images.

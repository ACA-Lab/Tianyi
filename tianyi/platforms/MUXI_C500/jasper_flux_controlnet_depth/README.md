# Jasper AI FLUX Depth ControlNet on MetaX C500

[Jasper Depth ControlNet](https://huggingface.co/jasperai/Flux.1-dev-Controlnet-Depth/tree/b23eefe9b09316b0f9e287a79479fae30889cff6)
uses the depth of a photograph to guide the layout of a generated image.
[DPT Hybrid MiDaS](https://huggingface.co/Intel/dpt-hybrid-midas/tree/11eaf7a1cf4bd70740697dbc216f98980c0aeb03)
estimates depth in FP32. [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
and ControlNet run in BF16 with model CPU offload.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference) and set `MUXI_RENDER_DEVICE` to your card's render node. Run from the repository root. The first run
downloads the base from ModelScope and both control models from Hugging Face.

Example input · [bench.jpg](../../../models/jasper_flux_controlnet_depth/bench.jpg)

```sh
bash tianyi/platforms/MUXI_C500/jasper_flux_controlnet_depth/run.sh \
  --image /workspace/tianyi/models/jasper_flux_controlnet_depth/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/jasper_flux_controlnet_depth/bench.png
```

The [author's example](https://huggingface.co/jasperai/Flux.1-dev-Controlnet-Depth/blob/b23eefe9b09316b0f9e287a79479fae30889cff6/README.md)
uses 28 steps, guidance 3.5 and conditioning scale 0.6. Both platforms
generate 512 × 512 images and seed a generator on the selected device.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 553 prompts and
seeds 42–594. Each device estimates depth from the same COCO photos.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model jasper_flux_controlnet_depth --full
```

The evaluator writes images and scores to
`outputs/jasper_flux_controlnet_depth/geneval553_muxic500/`.
Add `--score-only` to score the saved images again.

### A100 comparison

The original A100 preset uses 20 steps and 100 references. For the
28-step comparison, copy the full C500 run to
`outputs/jasper_flux_controlnet_depth/c500/geneval553/` on the A100 host.
Start with an empty `geneval553/` beside `c500/`. Copy only the inputs
into it so A100 generates its own images from the same 553 references.

```bash
base="$PWD/outputs/jasper_flux_controlnet_depth"
mkdir "$base/geneval553"
(
  cd "$base/c500/geneval553" || exit 1
  cp -R --parents requests.jsonl references images/*/metadata.jsonl "$base/geneval553/"
)
TIANYI_OUTPUT_DIR="$base/geneval553" bash scripts/run_a100.sh a100-cu124-py310 \
  python3 -m tianyi.platforms.MUXI_C500.jasper_flux_controlnet_depth.infer --requests /outputs/requests.jsonl
```

Score both sets of images with the same A100 detector. Compare
`geneval_overall` in each run's `geneval_metrics.json`.

```bash
python3 -m evaluation.geneval.evaluate --model jasper_flux_controlnet_depth --full --score-only
python3 -m evaluation.geneval.evaluate --model jasper_flux_controlnet_depth --full --score-only \
  --output-dir outputs/jasper_flux_controlnet_depth/c500
```

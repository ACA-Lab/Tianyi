# moeFussion v3.0.0 on MetaX C500

moeFussion v3.0.0 is an Anima-based checkpoint for anime illustrations.
The first run downloads [the uncond-0-fm checkpoint from Hugging Face](https://huggingface.co/LoliRimuru/moeFussion/tree/dc6ff2298aeeb56ac7318eb3fde126b7e72428c8).

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned render node. Run from the repository root.

```bash
bash tianyi/platforms/MUXI_C500/moefussion_v3/run.sh \
  --prompt 'a hillside village, stone steps and lanterns at dusk' --seed 42 \
  --output /outputs/moefussion_v3/example.png
```

The [A100 workflow](../../../models/moefussion_v3/workflow.json) samples
832 × 1144 images with 30 ER-SDE steps, the simple schedule and guidance 4.
ComfyUI uses BF16 for the model and VAE and FP16 for the text encoder.

## Evaluation

Run all 553 prompts with [GenEval](../../../../evaluation/geneval/MUXI_C500.md#moefussion-v300).

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model moefussion_v3 --full
```

Images and scores go to `outputs/moefussion_v3/geneval553_muxic500/`.
Use `--score-only` to rescore those images.

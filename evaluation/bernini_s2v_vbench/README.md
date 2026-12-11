# Bernini-R-S2V evaluation

The evaluator downloads the
[author's demo portrait and speech](https://huggingface.co/rzgar/Bernini-R-S2V/tree/94a67b44b54ed512a8b0eb44ac8ec1f088ea2336/ComfyUI-WanBerniniS2V_v2/demo_assets),
draws the original speaker mask and resamples the audio to 16 kHz mono.
The shared workflow uses seed 42 and generates one 81-frame clip.

```sh
python3 -m evaluation.bernini_s2v_vbench.evaluate
python3 -m evaluation.bernini_s2v_vbench.evaluate_MUXIC500
```

C500 uses the [inference setup](../../tianyi/platforms/MUXI_C500/bernini_r_s2v/README.md)
and writes the clip and metrics to `outputs/bernini_r_s2v/vbench-muxic500/`.
The evaluator reports the mean of nine VBench visual dimensions. The
demo has no action-class label or lip-sync annotation.

Using the same CPU evaluator, the C500 clip scored **0.53176** and the
A100 clip scored **0.53241**, a **0.12%** relative difference.

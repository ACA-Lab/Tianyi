# CoInteract on MLU590

[CoInteract](https://github.com/luoxyhappy/CoInteract/tree/8858e65e93d68f59c1bbb384720e4ff250b1b978)
animates a person holding a product. A speech recording drives the motion,
and the prompts in each CSV row describe the interaction.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

Paths in the CSV are relative to `--data-dir`. Each video takes its name from the audio file. The first run downloads Wan2.2-S2V, Wav2Vec2 and the [CoInteract checkpoint](https://huggingface.co/georgexin/cointeract) from Hugging Face.

The sample selects one row from the [author's CSV](https://github.com/luoxyhappy/CoInteract/blob/8858e65e93d68f59c1bbb384720e4ff250b1b978/examples/demos/demos.csv).

Example input · [cointeract-example](../../../models/cointeract/cointeract-example/)

```bash
bash tianyi/platforms/MLU_590/cointeract/run.sh \
  --csv /workspace/tianyi/models/cointeract/cointeract-example/demo.csv \
  --data-dir /workspace/tianyi/models/cointeract/cointeract-example
```

The [A100 settings](../../../models/cointeract/config.json) produce one
480 × 832 clip of 16 frames at 25 fps with eight steps and guidance 7.
The first clip uses seed 0. The model runs in BF16 on one MLU590 with
CPU offload. The CPU also computes the FP64 time embedding and the
complex128 rotary product.

## Evaluation

```bash
python3 evaluation/cointeract_vbench/evaluate_MLU590.py --model cointeract
```

The evaluator downloads the first author example and writes `000.mp4` and
`vbench_metrics.json` to `outputs/cointeract/vbench-mlu590/`. The score is
the mean of nine CPU VBench dimensions. The example has no human-action
label, so that dimension is omitted. Use `--score-only` to rescore the clip.

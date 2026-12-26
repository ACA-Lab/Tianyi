# CoInteract demo evaluation

The evaluator downloads the first [author demo](https://github.com/luoxyhappy/CoInteract/tree/8858e65e93d68f59c1bbb384720e4ff250b1b978/examples/demos),
including the reference person, product, speech and three prompt segments.
VBench measures nine dimensions on the 16-frame clip. The demo supplies no
human-action class label.

## A100

```bash
python3 -m evaluation.cointeract_vbench.evaluate
```

## MetaX C500

Set `MUXI_RENDER_DEVICE` and use the
[CoInteract C500 environment](../../tianyi/platforms/MUXI_C500/cointeract/).

```bash
python3 -m evaluation.cointeract_vbench.evaluate_MUXIC500
```

The CPU evaluation writes `vbench_metrics.json` in the output directory.
Use `--score-only` with an existing `000.mp4`. The paired demo scores were
**0.61407** on C500 and **0.61729** on A100.

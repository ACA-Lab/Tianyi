# LTX Best Face ID VBench evaluation

The benchmark uses the publisher's reference portrait, the prompt and seed
in [fixture.json](fixture.json), and one 121-frame output. It reports ten
VBench custom-input dimensions for clip quality and prompt alignment.

## MetaX C500

```sh
python3 -m evaluation.ltx_best_face_id_vbench.evaluate_MUXIC500
```

The evaluator scores on CPU and writes `vbench_metrics.json` under
`outputs/ltx_best_face_id_muxic500/`. Use `--score-only` to score an existing
`generated.mp4` in that directory.
[Inference setup](../../tianyi/platforms/MUXI_C500/ltx_best_face_id/README.md)

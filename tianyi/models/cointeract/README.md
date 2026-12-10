# CoInteract

Example input · [cointeract-example](cointeract-example/)

```sh
tianyi/models/cointeract/run.sh --csv /workspace/tianyi/models/cointeract/cointeract-example/demo.csv --data-dir /workspace/tianyi/models/cointeract/cointeract-example
python3 -m evaluation.cointeract_vbench.evaluate
```

The CSV supplies the speech audio, person and product images, and prompt segments. The archived run used one A100 with CPU offload, a single 480 × 832 clip with 16 frames, eight steps and guidance 7.0. The author command left the seed unset.

The first official demo clip scored **0.6172868355843963** across nine VBench quality dimensions. This single-clip proxy excludes human-action classification because the fixture has no class label. [Author code and demo](https://github.com/luoxyhappy/CoInteract/tree/8858e65e93d68f59c1bbb384720e4ff250b1b978) · [Weights](https://huggingface.co/georgexin/cointeract/tree/704dd2483387ae977828b3a04670fd641d79293d)

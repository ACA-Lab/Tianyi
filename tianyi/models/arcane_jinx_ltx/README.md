# Arcane Jinx LTX 2.3

Generate a clip on one A100.

```sh
bash tianyi/models/arcane_jinx_ltx/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/arcane_jinx_ltx/sample.mp4
```

The archived workflow sampled 33 frames at 576 × 320 with 8 steps and CFG 4. It encodes the output at 24 fps. The model receives the prefix `Nfj1nx` before each benchmark prompt. [Model release](https://huggingface.co/Cseti/LTX2.3-22B_Arcane-Jinx_v1/tree/d2b019874ff1f659c77775aa236092f5c2114827) · [ComfyUI workflow](workflow.json)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model arcane_jinx_ltx
```

All 15 archived videos decoded successfully. The mean across the 16 VBench dimensions was **0.626386**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

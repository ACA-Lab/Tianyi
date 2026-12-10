# LTX 2.3 10Eros v1.2 GGUF

Place the conditioning image in `outputs/` and generate a clip on one A100.

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx_10eros_v1_2_gguf/run.sh --image /workspace/tianyi/models/ltx_10eros_v1_2_gguf/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx_10eros_v1_2_gguf/sample.mp4
```

The archived workflow sampled 97 frames at 576 × 320 with 30 steps and CFG 4. It encodes the output at 24 fps. [Model release](https://huggingface.co/vantagewithai/LTX2.3-10Eros-1.2-GGUF/tree/daa86eb1fcff975dfb2ffb5a74336dd5c4858850) · [ComfyUI workflow](workflow.json)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx_10eros_v1_2_gguf
```

All 15 archived videos decoded successfully. The mean across the 10 VBench dimensions was **0.776457**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

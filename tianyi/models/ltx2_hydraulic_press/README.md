# LTX-2 Hydraulic Press

Place the conditioning image in `outputs/` and generate a clip on one A100.

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx2_hydraulic_press/run.sh --image /workspace/tianyi/models/ltx2_hydraulic_press/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx2_hydraulic_press/sample.mp4
```

The archived workflow sampled 121 frames at 576 × 320 with 8 steps and CFG 4. It encodes the output at 24 fps. The distilled LoRA also updates the text projection used by the 19B checkpoint. [Model release](https://huggingface.co/kabachuha/ltx2-hydraulic-press/tree/8039a35f20c2133969ed32b92af397b5f36d81d6) · [ComfyUI workflow](workflow.json)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx2_hydraulic_press
```

All 15 archived videos decoded successfully. The mean across the 10 VBench dimensions was **0.840442**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

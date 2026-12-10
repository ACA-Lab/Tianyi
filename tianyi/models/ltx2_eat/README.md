# LTX-2 Eat

Place the conditioning image in `outputs/` and generate a clip on one A100.

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx2_eat/run.sh --image /workspace/tianyi/models/ltx2_eat/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx2_eat/sample.mp4
```

The archived workflow sampled 65 frames at 512 × 512 with 8 steps and CFG 4. It encodes the output at 24 fps. The distilled LoRA also updates the text projection used by the 19B checkpoint. [Model release](https://huggingface.co/kabachuha/ltx2-eat/tree/999b0a645d2c6802272caeeb5118b5a3bab332f3) · [ComfyUI workflow](workflow.json)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx2_eat
```

All 15 archived videos decoded successfully. The mean across the 10 VBench dimensions was **0.732558**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

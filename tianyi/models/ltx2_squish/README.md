# LTX-2 Squish

Place the conditioning image in `outputs/` and generate a clip on one A100.

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx2_squish/run.sh --image /workspace/tianyi/models/ltx2_squish/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx2_squish/sample.mp4
```

The archived workflow sampled 65 frames at 512 × 512 with 8 steps and CFG 4. It encodes the output at 24 fps. The distilled LoRA also updates the text projection used by the 19B checkpoint. [Model release](https://huggingface.co/ovi054/LTX-2-19b-Squish-LoRA/tree/70efbe5e6a3c87ff2dfe8f7ddea5d05185092c07) · [ComfyUI workflow](workflow.json)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx2_squish
```

All 15 archived videos decoded successfully. The mean across the 10 VBench dimensions was **0.797951**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

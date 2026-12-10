# LTX-2 Inflate It

Place the conditioning image in `outputs/` and generate a clip on one A100.

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx2_inflate/run.sh --image /workspace/tianyi/models/ltx2_inflate/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx2_inflate/sample.mp4
```

The archived workflow sampled 121 frames at 576 × 320 with 8 steps and CFG 4. It encodes the output at 24 fps. The model receives the prefix `infl4t3 it` before each benchmark prompt. The distilled LoRA also updates the text projection used by the 19B checkpoint. [Model release](https://huggingface.co/kabachuha/ltx2-inflate-it/tree/19757ee504ca8f115a72e7ecc85101433bc09678) · [ComfyUI workflow](workflow.json)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx2_inflate
```

All 15 archived videos decoded successfully. The mean across the 10 VBench dimensions was **0.8003281078862221**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

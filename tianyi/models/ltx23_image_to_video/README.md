# LTX 2.3 Image to Video

Place the conditioning image in `outputs/` and generate a clip on one A100.

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx23_image_to_video/run.sh --image /workspace/tianyi/models/ltx23_image_to_video/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx23_image_to_video/sample.mp4
```

The archived workflow sampled 121 frames at 960 × 544 with 15 steps and CFG 4. It encodes the output at 24 fps. [Model release](https://huggingface.co/Lightricks/LTX-2.3/tree/c1521179de480464f366a98a9d9b2acc4cc097b9) · [ComfyUI workflow](workflow.json)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx23_image_to_video
```

All 15 archived videos decoded successfully. The mean across the 10 VBench dimensions was **0.8618371369477693**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

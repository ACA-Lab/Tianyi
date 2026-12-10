# LTX-Video 0.9.7 Depth IC-LoRA

A CPU Depth Anything V2 Small estimator converts each source image into a relative depth map. The map is normalized to its 2nd and 98th percentiles and repeated as a 17-frame, lossless H.264 control. The 13B development model uses only that depth sequence as its visual condition, with 30 Euler steps at CFG 3. [Publisher weights](https://huggingface.co/Lightricks/LTX-Video-ICLoRA-depth-13b-0.9.7/tree/d66e00210d13c37ea36b93d57efca10a41c2245f) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx097_depth_control/run.sh --image /workspace/tianyi/models/ltx097_depth_control/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx097_depth_control/sample.mp4
```

Run `M001119-depth-i2v-01` generated 15 videos with 17 frames at 896 × 512 and 24 fps. The static-control VBench-I2V proxy averaged **0.692225** across ten dimensions. [Frozen inputs and evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx097_depth_control
```

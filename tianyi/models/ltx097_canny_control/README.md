# LTX-Video 0.9.7 Canny IC-LoRA

The source crop and its 17-frame repetition guide the distilled model through the original Canny extraction and first-pass sampler. [Publisher weights](https://huggingface.co/Lightricks/LTX-Video-ICLoRA-canny-13b-0.9.7/tree/e825277b39299c0fa0205a271b5620f16aac8a7a) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx097_canny_control/run.sh --image /workspace/tianyi/models/ltx097_canny_control/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx097_canny_control/sample.mp4
```

Run `M001118-i2v-01` generated 15 videos with 17 frames at 896 × 512 and 24 fps. The static-control VBench-I2V proxy averaged **0.713318** across ten dimensions. [Frozen inputs and evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx097_canny_control
```

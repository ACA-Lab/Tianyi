# LingBot World Base Cam

The launcher downloads the publisher's pinned checkpoint and runs on eight A100s with FSDP and Ulysses sequence parallelism. The archived image-to-video run used 161 frames at 16 fps, the author's 70-step UniPC schedule, and the aspect ratio of the input image. The 15 benchmark clips were 624 × 624 with the optional camera input omitted. [Author implementation](https://github.com/Robbyant/lingbot-world)

Example input · [source.jpg](source.jpg)

```bash
bash tianyi/models/lingbot_world_base_cam/run.sh --image /workspace/tianyi/models/lingbot_world_base_cam/source.jpg --prompt "A brown bear in the water with a fish in its mouth." --output /outputs/lingbot.mp4
python3 -m evaluation.vbench_i2v.evaluate --model lingbot_world_base_cam
```

The archived VBench I2V score was **0.8820859716044029** over all 15 frozen image and prompt pairs. [VBench I2V protocol](../../../evaluation/vbench_i2v/README.md)

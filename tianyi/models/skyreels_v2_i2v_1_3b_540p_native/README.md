# SkyReels V2 I2V 1.3B 540P Native

Generate video from an image with the publisher's native pipeline and one A100. The archived clips contain 97 frames at 960 × 544 and 24 fps. [Checkpoint](https://huggingface.co/Skywork/SkyReels-V2-I2V-1.3B-540P/tree/e86231f3882225e5a93eeec740c77bc7f01954ca) · [Sampling arguments](config.json)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/skyreels_v2_i2v_1_3b_540p_native/run.sh --image /workspace/tianyi/models/skyreels_v2_i2v_1_3b_540p_native/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/skyreels_v2_i2v_1_3b_540p_native/sample.mp4
```

All 15 frozen clips decoded. Their VBench I2V mean across 10 dimensions was **0.8502409204701771**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate.py --model skyreels_v2_i2v_1_3b_540p_native
```

# Wan2.2 I2V 14B INT8 W8A8

ComfyUI runs the high- and low-noise INT8 experts sequentially on an A100. The workflow uses 20 UniPC steps split 10/10, CFG 5 and shift 7. It renders 17 frames at 320 × 512 and writes an 8 fps MP4. [Checkpoint](https://huggingface.co/berryber09/Wan2.2-I2V-14B-INT8-W8A8/tree/920a8a302fd73af29b700e9d2008acc23df68b92)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan22_i2v_int8_w8a8/run.sh --image /workspace/tianyi/models/wan22_i2v_int8_w8a8/bear.jpg --prompt 'A bear turns toward the river bank.' --seed 42 --output /outputs/bear.mp4
```

When the Hub requires access, an authorized copy of the two checkpoint files can be used by setting `TIANYI_WAN_INT8_SOURCE` to the rclone remote directory that holds them. The launcher uses the host rclone configuration and verifies the checkpoint hashes before caching the files.

The archived mean across the ten VBench I2V dimensions was **0.7943244333241695** on 15 frozen samples. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan22_i2v_int8_w8a8 --expected-frames 17
```

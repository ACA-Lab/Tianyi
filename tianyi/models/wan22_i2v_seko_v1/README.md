# Wan2.2 I2V Seko V1

Separate rank-64 LoRAs apply at strength 1 to the high- and low-noise experts. The sampler switches experts after the first two of four steps. LightX2V uses DMD2, PyTorch SDPA, block offload and guidance 1 on one A100. The 15 archived samples decoded at 960 × 960, 81 frames and 16 fps. [Checkpoint](https://huggingface.co/lightx2v/Wan2.2-Lightning/tree/18bccf8884ec0a078eed79785eb4ef13ea16ce1e) · [Base model](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B/tree/206a9ee1b7bfaaf8f7e4d81335650533490646a3)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan22_i2v_seko_v1/run.sh --image /workspace/tianyi/models/wan22_i2v_seko_v1/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan22_i2v_seko_v1/sample.mp4
```

Run `M001141-i2v-06` scored **0.7921101031160184** over the 10 VBench dimensions. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan22_i2v_seko_v1
```

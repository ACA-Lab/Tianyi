# Wan2.1 I2V LightX2V Step Distill

The rank-64 LoRA applies at strength 1 to the native Wan2.1 I2V 14B model. LightX2V uses DMD2, PyTorch SDPA, block offload and guidance 1 on one A100. The 15 archived samples decoded at 624 × 624, 81 frames and 16 fps. [Checkpoint](https://huggingface.co/lightx2v/Wan2.1-I2V-14B-480P-StepDistill-CfgDistill-Lightx2v/tree/fef288b326f4fed6d2983b9800c35363da31fcfe) · [Base model](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/tree/6b73f84e66371cdfe870c72acd6826e1d61cf279)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan21_i2v_lightx2v_distill/run.sh --image /workspace/tianyi/models/wan21_i2v_lightx2v_distill/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan21_i2v_lightx2v_distill/sample.mp4
```

Run `M001131-i2v-07` scored **0.7833925349071361** over the 10 VBench dimensions. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan21_i2v_lightx2v_distill
```

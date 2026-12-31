# Phantom Wan 14B FusionX Q6_K on Ascend 910B

The runner downloads the [Phantom checkpoint](https://huggingface.co/QuantStack/Phantom_Wan_14B_FusionX-GGUF) and [Wan text encoder and VAE](https://huggingface.co/Comfy-Org/Wan-2.1). The NPU decodes the Q6_K weights during each of the eight UniPC steps.

```bash
bash tianyi/platforms/Ascend_910B/phantom_wan14b_fusionx_q6_k/run.sh \
    --image /workspace/tianyi/models/phantom_wan14b_fusionx_q6_k/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

The 15 [VBench I2V](../../../../evaluation/vbench_i2v/) clips have 25 frames each at 24 fps. Scores averaged **0.769711** on 910B and **0.769127** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model phantom_wan14b_fusionx_q6_k
```

# Phantom Wan 14B FusionX Q6_K on Ascend 910B

The runner downloads the [Phantom checkpoint](https://huggingface.co/QuantStack/Phantom_Wan_14B_FusionX-GGUF) and [Wan text encoder and VAE](https://huggingface.co/Comfy-Org/Wan-2.1). Each clip has 25 frames at 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/phantom_wan14b_fusionx_q6_k/run.sh --image /workspace/tianyi/models/phantom_wan14b_fusionx_q6_k/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/bear.mp4
```

Evaluate the 15 [VBench I2V samples](../../../../evaluation/vbench_i2v/).

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model phantom_wan14b_fusionx_q6_k
```

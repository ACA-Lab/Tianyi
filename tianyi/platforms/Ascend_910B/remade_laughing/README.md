# Remade Laughing on Ascend 910B

The runner downloads the [Laughing LoRA](https://huggingface.co/Remade-AI/Laughing/tree/bdd8ff128de62ee33640554c6250d2d4bccd0607), [Wan2.1 I2V](https://huggingface.co/Comfy-Org/Wan-2.1) and [encoders](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P). It generates 33 frames at 480 × 480 and saves the clip at 16 fps.

```sh
tianyi/platforms/Ascend_910B/remade_laughing/run.sh \
  --image /workspace/tianyi/models/remade_laughing/portrait.jpg \
  --prompt "A person smiles and starts laughing." --seed 42 --output /outputs/laughing.mp4
```

Evaluate the 15 [VBench I2V pairs](../../../../evaluation/vbench_i2v/) on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_laughing
```

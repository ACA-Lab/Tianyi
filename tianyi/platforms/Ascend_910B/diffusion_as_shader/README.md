# Diffusion-As-Shader on Ascend 910B

The runner downloads [Diffusion-As-Shader](https://huggingface.co/EXCAI/Diffusion-As-Shader) and [MoGe](https://huggingface.co/Ruicheng/moge-vitl). MoGe estimates depth from the input image. Each request generates 49 frames at 720 × 480 and 8 fps.

```sh
bash tianyi/platforms/Ascend_910B/diffusion_as_shader/run.sh \
  --image /workspace/tianyi/models/diffusion_as_shader/bear.jpg \
  --prompt "A brown bear catches a fish" --output /outputs/result.mp4
```

The 15 [VBench I2V](../../../../evaluation/vbench_i2v/) pairs scored **0.770487** on 910B and **0.747917** on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model diffusion_as_shader
```

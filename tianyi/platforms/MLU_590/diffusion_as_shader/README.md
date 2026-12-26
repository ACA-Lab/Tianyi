# Diffusion-As-Shader on MLU590

[Diffusion-As-Shader](https://github.com/IGL-HKUST/DiffusionAsShader) turns a still image and a prompt into a video. MoGe estimates the scene geometry from the image and projects it into tracking maps for CogVideoX.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The first run downloads [Diffusion-As-Shader](https://huggingface.co/EXCAI/Diffusion-As-Shader) and [MoGe](https://huggingface.co/Ruicheng/moge-vitl) from Hugging Face.

Example input · [bear.jpg](../../../models/diffusion_as_shader/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/diffusion_as_shader/run.sh \
  --image /workspace/tianyi/models/diffusion_as_shader/bear.jpg \
  --prompt 'A brown bear catches a fish' \
  --seed 42 --output /outputs/result.mp4
```

The BF16 pipeline runs 50 DPM steps with dynamic guidance 6.0. It writes 49 frames at 720 × 480 and 8 fps to `outputs/result.mp4`.

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) generates one video for each of 15 image and prompt pairs and reports the mean of ten scores.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model diffusion_as_shader
```

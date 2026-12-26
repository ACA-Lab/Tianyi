# Diffusion-As-Shader on MetaX C500

Diffusion-As-Shader generates a video from an image and prompt. MoGe
estimates geometry from each input and renders its tracking condition.
Both platforms use BF16 for the text encoder, transformer and VAE. The
sampler generates 49 frames at 720 × 480 and 8 fps, with 50 steps and
guidance 6. [Author implementation](https://github.com/IGL-HKUST/DiffusionAsShader) · [Published weights](https://huggingface.co/EXCAI/Diffusion-As-Shader)

## Inference

Build the shared C500 image and select the allocated render node. The launcher downloads the pinned Diffusion-As-Shader
and MoGe checkpoints on first use.
[C500 setup](../whitebox_cartoonizer/README.md)

Example input · [bear.jpg](../../../models/diffusion_as_shader/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/diffusion_as_shader/run.sh \
  --image /workspace/tianyi/models/diffusion_as_shader/bear.jpg \
  --prompt 'A brown bear catches a fish' \
  --seed 42 --output /outputs/result.mp4
```

## Evaluation

Both platforms use 15 fixed VBench I2V image and prompt pairs. The C500
evaluator scores ten dimensions on CPU. The aligned BF16 run scored
0.748834 on C500 and 0.747917 on A100.
[VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model diffusion_as_shader
```

# Wan2.2 TI2V 5B Turbo Q3_K_L on MetaX C500

Wan2.2 TI2V animates a reference image from a text prompt. This workflow
uses four Euler steps with the simple scheduler, guidance 1 and flow shift
5. Both platforms use FP16 sampling and a BF16 VAE. ComfyUI saves a
1280 × 704 MP4 with 121 frames at 16 fps.
[Checkpoint](https://huggingface.co/hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF/tree/9873ba175b4b204a81f4a43c9644e6c385ee4459)
· [Workflow](../../../models/wan22_ti2v_5b_turbo_q3_k_l/workflow.json)

Build the shared C500 image and put the reference image in the output
directory. The launcher downloads the pinned weights.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/wan22_ti2v_5b_turbo_q3_k_l/run.sh \
  --image /outputs/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan22-ti2v.mp4
```

The benchmark uses the same 15 image and prompt pairs as A100 and computes
all ten VBench-I2V dimensions on CPU.
[VBench-I2V setup](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_ti2v_5b_turbo_q3_k_l
```

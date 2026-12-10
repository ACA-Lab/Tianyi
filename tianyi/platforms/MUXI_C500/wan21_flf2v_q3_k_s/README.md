# Wan2.1 FLF2V 720p Q3_K_S on MetaX C500

Wan2.1 FLF2V animates a reference image from a text prompt. This workflow
conditions on the first frame and uses 30 UniPC steps, guidance 5, FP16
sampling, and BF16 VAE decoding. It exports a 720 × 1280 MP4 with 49 frames
at 16 fps. [Checkpoint](https://huggingface.co/city96/Wan2.1-FLF2V-14B-720P-gguf/tree/0fef557a0a13cbe66000526d2161436e693de93a)
· [Workflow](../../../models/wan21_flf2v_q3_k_s/workflow.json)

Build the shared C500 image from the repository root and put the reference
image in the output directory. The launcher downloads the pinned weights.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/wan21_flf2v_q3_k_s/run.sh \
  --image /outputs/reference.jpg --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan21-flf2v.mp4
```

Evaluate the same 15 image and prompt pairs used on A100. The scorer
downloads the public judge weights and runs all ten dimensions on CPU.
[VBench-I2V setup](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_flf2v_q3_k_s
```

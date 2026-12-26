# Wan2.1 Fun V1.1 1.3B InP

Wan2.1 Fun InP supports video inpainting. This text-to-video entry uses the model's blank video and mask conditioning, with the same BF16 sampling, 50 flow-matching steps, guidance 6, and schedule shift 3 as A100. C500 enables the A100-compatible random generator used for acceptance. [Published weights](https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP/tree/fc913c34361f4ec879e2f9c78b4f11ae50a937d1)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the checkpoint on first use.

```sh
bash tianyi/platforms/MUXI_C500/wan21_fun_v11_1_3b_inp/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21-fun.mp4
```

Each clip has 81 frames at 832 × 480 and 16 fps. The separate VBench evaluator uses 15 prompts and seeds 42–56. The archived 16-dimension means were 0.585482 on C500 and 0.585195 on A100. [Frozen prompts and evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_fun_v11_1_3b_inp
```

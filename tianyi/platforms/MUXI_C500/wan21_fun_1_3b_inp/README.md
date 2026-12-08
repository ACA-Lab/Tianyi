# Wan2.1 Fun 1.3B InP

Wan2.1 Fun InP is a video inpainting model. The text-to-video pipeline uses the author's empty video and mask as conditioning. Both platforms use BF16 with TeaCache, 50 flow-matching steps, guidance 6 and schedule shift 3. [Published weights](https://huggingface.co/alibaba-pai/Wan2.1-Fun-1.3B-InP/tree/9bcbbcf673c0e6a996df6f3f25bee596ffa36d47)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the weights from Hugging Face on first use and generates an MP4 with 81 frames at 832 × 480 and 16 fps.

```sh
bash tianyi/platforms/MUXI_C500/wan21_fun_1_3b_inp/run.sh \
  --prompt 'a car driving down a road' --seed 42 --output /outputs/wan21-fun.mp4
```

The separate evaluator generates one clip for each of the 15 VBench prompts with seeds 42–56. Using the same VideoX-Fun encoder and scoring both sets on C500, the 16-dimension mean was 0.626155 for C500 generation and 0.639491 for A100 generation. [Prompts and evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_fun_1_3b_inp
```

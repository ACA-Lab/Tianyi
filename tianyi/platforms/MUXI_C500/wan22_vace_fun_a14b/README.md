# Wan2.2 VACE Fun A14B

The Wan2.2 VACE Fun checkpoint generates video from text. This entry uses BF16, sequential CPU offload, and full-context MACA attention. The sampler matches A100 with 50 flow-matching steps, guidance 5, and 81 frames at 832 × 480 and 16 fps. [Published weights](https://huggingface.co/alibaba-pai/Wan2.2-VACE-Fun-A14B/tree/4438caabbfdd7437bbb0283d86cb200d1b7223ba)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the checkpoint from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/wan22_vace_fun_a14b/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan22-vace.mp4
```

The separate VBench evaluator uses 15 prompts and seeds 42–56 and checks all 81 frames per clip. The archived 16-dimension means were 0.664712 on C500 and 0.661911 on A100. [Frozen prompts and evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_vace_fun_a14b
```

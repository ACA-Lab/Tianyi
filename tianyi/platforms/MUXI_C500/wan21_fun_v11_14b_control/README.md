# Wan2.1 Fun V1.1 14B Control

Wan2.1 Fun Control can guide video generation with visual inputs. This text-to-video entry runs with empty visual inputs and keeps the A100 settings of BF16, 20 flow-matching steps, guidance 6, and schedule shift 5. [Published weights](https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-14B-Control/tree/d4d4513ee56cc9db003780fb1e63feb1b4e0c5d8)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the checkpoint from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/wan21_fun_v11_14b_control/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21-control.mp4
```

Each clip has 49 frames at 576 × 832 and 8 fps. The separate VBench evaluator uses 15 prompts and seeds 42–56. The archived 16-dimension means were 0.614990 on C500 and 0.610540 on A100. [Frozen prompts and evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_fun_v11_14b_control
```

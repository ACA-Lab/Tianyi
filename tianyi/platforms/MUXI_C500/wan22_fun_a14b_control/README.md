# Wan2.2 Fun A14B Control

Wan2.2 Fun Control generates video from a prompt, a reference image, and a pose sequence. This entry uses the author's bundled pose clip and preserves the A100 settings of BF16 inference, 50 flow-matching steps, guidance 6, and schedule shift 5. [Published weights](https://huggingface.co/alibaba-pai/Wan2.2-Fun-A14B-Control/tree/297be6d520f54908e124be0298e2317ee50ffdf4) · [Author's pose clip](https://github.com/aigc-apps/VideoX-Fun/blob/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515/asset/pose.mp4)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the checkpoint from Hugging Face on first use.

Example input · [bear.jpg](../../../models/wan22_fun_a14b_control/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan22_fun_a14b_control/run.sh \
  --prompt 'a brown bear in the water' \
  --image /workspace/tianyi/models/wan22_fun_a14b_control/bear.jpg --seed 42 \
  --output /outputs/wan22-control.mp4
```

The output has 81 frames at 480 × 832 and 16 fps. The separate VBench-I2V evaluator uses the 15 frozen prompts and reference images. With the author's video encoder on both platforms, the 10-dimension means were 0.863133 for the C500 archive and 0.865798 for the A100 rerun. [Dataset and evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_fun_a14b_control
```

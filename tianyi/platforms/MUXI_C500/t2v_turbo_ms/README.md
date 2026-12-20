# T2V-Turbo MS on MetaX C500

[T2V-Turbo MS](https://github.com/Ji4chenLi/t2v-turbo/tree/eaae323f10d136796a33e8f5304ed50e40def570)
generates a two-second video from a prompt in four steps. The launcher downloads
the [ModelScope 1.7B base](https://huggingface.co/ali-vilab/text-to-video-ms-1.7b/tree/8227dddca75a8561bf858d604cc5dae52b954d01)
and the [distilled LoRA](https://huggingface.co/jiachenli-ucsb/T2V-Turbo-MS/blob/2c7a54678e803377949a3147db5d6b843b67a4fa/unet_lora.pt).
The [A100 settings](../../../models/t2v_turbo_ms/config.json) give 16 frames
at 256 × 256 and 8 fps with FP16 weights and guidance 7.5.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned render node. C500 uses eager
CLIP attention for the causal mask. To match A100 rounding in the initial
noise and scheduler steps, export the shared lookup table once on an A100.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.pyramid_flow_sd3.capture_trig
```

Copy `outputs/a100-trig.npz` to the C500 host's `outputs/` directory.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/t2v_turbo_ms/run.sh \
  --prompt 'A river reflects the sunrise' --seed 42 --output /outputs/river.mp4
```

## Evaluation

Keep `TIANYI_ASSET_DIR` set. [VBench](../../../../evaluation/vbench_t2v/README.md)
scores 15 clips on CPU. The mean over 16 dimensions was **0.659839** on C500
and **0.674767** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model t2v_turbo_ms
```

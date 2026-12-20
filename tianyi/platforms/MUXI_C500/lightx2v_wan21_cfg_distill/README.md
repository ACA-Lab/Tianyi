# LightX2V Wan2.1 14B StepDistill-CfgDistill on MetaX C500

[LightX2V Wan2.1 StepDistill-CfgDistill](https://huggingface.co/lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill) (M001137) generates 81 frames at 832 × 480 and 16 fps from a text prompt. It uses the [A100 sampling settings](../../../models/lightx2v_wan21_cfg_distill/sampling.json) with four denoising steps, shift 5, BF16 weights and CPU offload. The distilled model runs with classifier-free guidance disabled. C500 splits attention queries into chunks while keeping the full set of keys for each sequence.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads the checkpoint, text encoder, tokenizer and VAE from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/lightx2v_wan21_cfg_distill/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) generates one video per prompt with seeds 42–56, then scores the 15 videos on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model lightx2v_wan21_cfg_distill
```

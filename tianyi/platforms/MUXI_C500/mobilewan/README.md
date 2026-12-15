# MobileWan on MetaX C500

MobileWan generates short videos with a pruned ReHyAT transformer in the Wan2.2 TI2V pipeline. The [A100 configuration](../../../models/mobilewan/config.json) uses FP16, 30 FlowMatch Euler steps and guidance 7.5. The VAE decodes a 16-frame request into 17 frames at 512 × 512 and 8 fps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The runner downloads the [MobileWan transformer](https://huggingface.co/Qualcomm-AI-Research/mobilewan) and [Wan2.2 base components](https://modelscope.cn/models/Wan-AI/Wan2.2-TI2V-5B-Diffusers) on first use.

```sh
bash tianyi/platforms/MUXI_C500/mobilewan/run.sh \
  --prompt "A heron standing by a pond" --seed 42 --output /outputs/heron.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses the [50 frozen prompts](../../../../evaluation/vbench_t2v/fixtures50.json) with CPU seeds 42–91. The evaluator checks all 17 frames of each clip and averages 16 visual dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model mobilewan
```

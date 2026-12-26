# MobileWan on MetaX C500

MobileWan uses a pruned ReHyAT transformer to generate video from text.
The [three-step sampler](config.json) runs in BF16 with FlowMatch Euler and
guidance 1.0. Each clip has 81 frames at 832 × 480 and plays at 16 fps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The runner downloads the [MobileWan transformer](https://huggingface.co/Qualcomm-AI-Research/mobilewan) and [Wan2.2 base components](https://modelscope.cn/models/Wan-AI/Wan2.2-TI2V-5B-Diffusers) on first use.

```sh
bash tianyi/platforms/MUXI_C500/mobilewan/run.sh \
  --prompt "A heron standing by a pond" --seed 42 --output /outputs/heron.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses the [50 frozen prompts](../../../../evaluation/vbench_t2v/fixtures50.json) with seeds 42–91 on the card. The evaluator checks all 81 frames of each clip and averages 16 visual dimensions on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model mobilewan
```

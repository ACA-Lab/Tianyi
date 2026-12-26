# Wan2.2 UnifiedReward Flex on MetaX C500

This text-to-video model applies the UnifiedReward Flex LoRA to both Wan2.2 denoising experts at strength 2. The [A100 settings](../../../models/wan22_unifiedreward_flex/config.json) use BF16, 12 UniPC steps, flow shift 4 and guidance 4. Each clip contains nine 448 × 256 frames at 8 fps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The first run downloads [Wan2.2 T2V A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) and the [LoRA](https://huggingface.co/CodeGoat24/Wan2.2-T2V-A14B-UnifiedReward-Flex-lora). The pipeline offloads idle components to CPU.

```sh
bash tianyi/platforms/MUXI_C500/wan22_unifiedreward_flex/run.sh \
  --prompt 'a bear in the water' --seed 42 --output /outputs/bear.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates 15 clips using seeds 42 through 56 and scores them on CPU across 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_unifiedreward_flex
```

# AnimeGen T2V on MetaX C500

AnimeGen turns text into anime clips. It pairs two denoisers with high- and low-noise Lightning adapters at strengths 2 and 1. The [A100 configuration](../../../models/animegen_t2v/config.json) uses FP8 storage, BF16 computation and an FP32 VAE. Eight FlowMatch Euler steps with shift 3 and guidance 1 produce 81 frames at 832 × 480 and 16 fps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The first run fetches [AnimeGen](https://huggingface.co/aidealab/AnimeGen-T2V), [Wan2.2 components](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) and [Lightning adapters](https://huggingface.co/lightx2v/Wan2.2-Lightning) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/animegen_t2v/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates one clip per prompt with seeds 42 through 56 and scores all 15 clips on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animegen_t2v
```

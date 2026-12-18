# LightX2V Wan2.1 CausVid on MetaX C500

[Wan2.1 CausVid](https://huggingface.co/lightx2v/Wan2.1-T2V-14B-CausVid)
generates a video from text in three overlapping fragments. The runner
joins them into a 225-frame clip at 832 × 480 and 16 fps. It uses the
[A100 schedule](../../../models/lightx2v_wan21_causvid/sampling.json)
with nine denoising steps per block, guidance 6, shift 8 and BF16 weights.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads
the checkpoint from Hugging Face. C500 offloads weights to the CPU and
processes long attention sequences in groups of five heads, keeping the
full sequence for each head.

```sh
bash tianyi/platforms/MUXI_C500/lightx2v_wan21_causvid/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates one clip
for each of 15 prompts with seeds 42–56. The CPU evaluator averages the
16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model lightx2v_wan21_causvid
```

# Wan2.1 Origami LoRA on MetaX C500

The [Origami LoRA](https://huggingface.co/shauray/Origami_WanLora) gives
[Wan2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers)
videos a folded-paper look. The runner adds `origami, ` to the prompt and
uses the [A100 settings](../../../models/wan_origami_lora/config.json).
Each video has 81 frames at 720 × 480 and plays at 16 fps.

## Inference

Follow the [C500 setup](../README.md#setup) and place the
[shared noise table](../pyramid_flow_sd3/README.md#inference) in
`outputs/a100-trig.npz`. The first run downloads both checkpoints
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/wan_origami_lora/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

The BF16 transformer runs 50 UniPC steps with guidance 5 and flow shift 5.
The VAE uses FP32. In the UMT5 encoder, C500 computes the attention products
and GELU cube in FP32 and rounds each result back to BF16.

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/MUXI_C500.md#origami-on-c500)
generates 15 videos with seeds 42–56 and reports the mean of 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan_origami_lora
```

# DAMO Text-to-Video 1.7B on MetaX C500

This text-to-video pipeline turns a prompt into a 50-second clip. It uses
the [published long-video configuration](https://huggingface.co/ali-vilab/text-to-video-ms-1.7b)
with model CPU offload and VAE slicing.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to one allocated render node. The first run downloads
the [checkpoint](https://huggingface.co/ali-vilab/text-to-video-ms-1.7b/tree/8227dddca75a8561bf858d604cc5dae52b954d01)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/damo_text_to_video/run.sh \
  --prompt 'A person swimming in the ocean.' \
  --seed 42 --output /outputs/swimmer.mp4
```

The FP16 pipeline runs 25 DPM-Solver steps with guidance 8 and writes
200 frames at 576 × 320 and 4 fps.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 clips on CPU.
The mean across 16 dimensions was 0.405125 on C500 and 0.405790 on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model damo_text_to_video
```

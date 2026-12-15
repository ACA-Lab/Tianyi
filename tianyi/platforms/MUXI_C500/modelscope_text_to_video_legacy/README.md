# ModelScope Text-to-Video 1.7B Legacy on MetaX C500

[ModelScope 1.7B Legacy](https://huggingface.co/ali-vilab/text-to-video-ms-1.7b-legacy) generates a 16-frame clip at 576 × 320 and 4 fps from a prompt. Both platforms use FP16, model CPU offload and [25 DPM-Solver steps with guidance 8](../../../models/modelscope_text_to_video_legacy/config.json).

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the model from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/modelscope_text_to_video_legacy/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates 15 videos with seeds 42–56 and reports the mean across 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model modelscope_text_to_video_legacy
```

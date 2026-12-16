# Tune-A-Video Redshift Man Skiing on MetaX C500

Tune-A-Video learns motion from a short clip and generates variations from text. This checkpoint was trained on a skiing sequence. The [A100 settings](../../../models/tuneavideo_redshift_man_skiing/config.json) produce eight 512 × 512 frames at 8 fps with FP16, 50 PNDM steps and guidance 7.5.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the [checkpoint](https://huggingface.co/Tune-A-Video-library/redshift-man-skiing) and the [SD 1.5 safety checker](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) on first use. It checks each frame on CPU before writing the clip.

```sh
bash tianyi/platforms/MUXI_C500/tuneavideo_redshift_man_skiing/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) generates one clip for each of the 15 prompts with seeds 42 through 56. Scoring runs on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model tuneavideo_redshift_man_skiing
```

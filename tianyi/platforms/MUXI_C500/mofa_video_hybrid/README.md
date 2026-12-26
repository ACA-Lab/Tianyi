# MOFA-Video-Hybrid on MetaX C500

[MOFA-Video-Hybrid](https://huggingface.co/MyNiuuu/MOFA-Video-Hybrid)
animates a portrait using facial landmarks extracted from a driver video.
The C500 runner uses the A100 landmark extractor and sampling settings.
It generates 25 frames at 512 × 512 and saves the video at 20 fps.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to your assigned card. The first run downloads
the checkpoints from Hugging Face. For the initial noise, reuse the
[A100 lookup table](../pyramid_flow_sd3/README.md#inference) in `outputs/`.

Example inputs · [sample-request.json](../../../models/mofa_video_hybrid/sample-request.json) · [portrait.jpg](../../../models/mofa_video_hybrid/portrait.jpg) · [portrait-first-25.mp4](../../../models/mofa_video_hybrid/portrait-first-25.mp4)

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/mofa_video_hybrid/run.sh \
  --requests /workspace/tianyi/models/mofa_video_hybrid/sample-request.json
```

## Evaluation

Keep `TIANYI_ASSET_DIR` set. The [landmark benchmark](../../../../evaluation/mofa_landmarks/)
downloads four Wikimedia Commons videos and measures how closely generated
faces follow 15 driver clips.

```sh
python3 -m evaluation.mofa_landmarks.evaluate_MUXIC500 --model mofa_video_hybrid
```

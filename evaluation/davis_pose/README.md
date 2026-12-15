# DAVIS pose adherence

The benchmark reads 15 windows of 33 consecutive frames from DAVIS 2017 validation and thumbnails each source frame to fit 512 × 512. DWPose estimates body, hands and face from the source images on CPU and renders the pose guides. Each window has a manually written caption and seed 1121 plus its zero-based position. [DAVIS](https://davischallenge.org/davis2017/code.html) · [Window list](windows.json) · [DWPose implementation](https://github.com/Fannovel16/comfyui_controlnet_aux/tree/0cd290477128d42cdc3e76a826a402d866e8c684)

The evaluator estimates the pose again on generated frames 0, 8, 16, 24 and 32. It chooses the person with the largest visible body-keypoint bounding box separately in each frame. Coordinates are normalized by image width and height. For each shared body joint with confidence ≥ 0.30, it divides the distance by the source bounding-box diagonal and scores it as exp(−d²/(2 × 0.10²)). A missing person or fewer than six shared joints gives zero. The score averages joints, then frames, then windows. It measures agreement between two sets of estimated poses.

## MetaX C500

Follow the [LTX-Video setup](../../tianyi/platforms/MUXI_C500/ltx097_pose_control/README.md).
The evaluator downloads DAVIS and the DWPose weights, extracts guides on the
CPU and generates 15 clips with seeds 1121–1135. The same CPU estimator
scores frames 0, 8, 16, 24 and 32. Find the per-frame scores and the mean in
`outputs/davis_pose/muxic500/metrics.json`.

```sh
python3 -m evaluation.davis_pose.evaluate_MUXIC500 --model ltx097_pose_control
```

# LTX-Video 0.9.7 Pose Control on MLU590

The [pose IC-LoRA](https://huggingface.co/Lightricks/LTX-Video-ICLoRA-pose-13b-0.9.7) guides [LTX-Video 13B](https://huggingface.co/Lightricks/LTX-Video) with 33 consecutive pose maps. The [workflow](../../../models/ltx097_pose_control/workflow.json) uses strength 1, CFG 3 and 30 Euler ancestral steps to generate a 576 × 320 video at 24 fps.

## Inference

Generate the shared math tables once on an A100 with `python3 -m scripts.build_mlu590_sincos`. Copy `tianyi/a100-sincos` under the Hugging Face cache on the MLU host, or mount the same cache on both hosts.

The launcher uses the existing `tianyi:a100-cu124` image without GPU access for PyTorch 2.6 CPU VAE encoding. The MLU590 image runs BF16 denoising on the card and tiled VAE decoding on CPU. The launcher removes intermediate latents after each run.

Example input · [pose-guides](../../../models/ltx097_pose_control/pose-guides/)

```sh
bash tianyi/platforms/MLU_590/ltx097_pose_control/run.sh \
  --poses /workspace/tianyi/models/ltx097_pose_control/pose-guides \
  --prompt 'A dancer raises both arms in a public plaza.' \
  --output /outputs/dance.mp4
```

## Evaluation

The [DAVIS evaluator](../../../../evaluation/davis_pose/README.md) prepares 15 windows and compares DWPose body keypoints on frames 0, 8, 16, 24 and 32. Mean pose similarity across 75 frames was **0.472989** on MLU590 and **0.494884** on A100.

```sh
python3 evaluation/davis_pose/evaluate_MLU590.py --model ltx097_pose_control
```

For separate hosts, run `prepare` and `evaluate` on MLU590 and `encode` on the host with `tianyi:a100-cu124`. Share `outputs/ltx097_pose_control/davis-mlu590/` or copy `poses/` and `requests.jsonl` to the encoder, then copy `pose-cache/` back.

```sh
python3 evaluation/davis_pose/evaluate_MLU590.py --model ltx097_pose_control --stage prepare
python3 evaluation/davis_pose/evaluate_MLU590.py --model ltx097_pose_control --stage encode
python3 evaluation/davis_pose/evaluate_MLU590.py --model ltx097_pose_control --stage evaluate
```

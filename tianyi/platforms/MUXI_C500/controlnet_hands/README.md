# ControlNet Hands

ControlNet Hands generates an image from a text prompt and a rendered hand skeleton. It uses the published Stable Diffusion and ControlNet weights in FP16 with 24 UniPC steps and guidance 7.5, matching the A100 acceptance settings. [Published checkpoint](https://huggingface.co/vllab/controlnet-hands/tree/a98aae5dbdb92ef5787f70bd633fe19dd28a2be0)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. Place a 512 × 512 hand skeleton image in the launcher output directory, mounted as `/outputs` inside the container.

```sh
bash tianyi/platforms/MUXI_C500/controlnet_hands/run.sh \
  --image /outputs/pose.png \
  --prompt 'A realistic photograph of a smiling person holding up a right hand peace sign, outdoor rally, detailed natural fingers' \
  --negative-prompt 'extra fingers, deformed hand, blurry, watermark' \
  --seed 42 --output /outputs/hand.png
```

The separate evaluation reconstructs the 100 frozen peace-sign controls and scores four finger states with MediaPipe. The archived finger-state accuracy was 0.260 on C500 and 0.255 on A100. [Evaluation protocol](../../../../evaluation/hands_pose100/README.md)

```sh
python3 -m evaluation.hands_pose100.evaluate_MUXIC500
```

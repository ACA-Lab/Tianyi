# AnyPose (M001143)

The first MLU holds the text encoder, VAE and transformer blocks 0–25. The second holds blocks 26–59 and the output layers. Set `MLU_CARD` and `MLU_CARD2` to select the two cards if they differ from 0 and 1.

```bash
bash tianyi/platforms/MLU_590/anypose/run.sh --image /outputs/portrait.png /outputs/pose.png --prompt 'Match the pose in the second image' --output /outputs/edited.png
python3 evaluation/pose_photo_transfer/evaluate_MLU590.py --model anypose
```

The archived slow ImgEdit Judge scored **0.666** over 50 portrait and pose pairs.

# AnyPose on Ascend 910B

Save the portrait and pose reference as `outputs/input.jpg` and `outputs/reference.jpg`. The runner downloads [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) with the [LoRA](https://huggingface.co/lilylilith/AnyPose).

```bash
bash tianyi/platforms/Ascend_910B/anypose/run.sh --image /outputs/input.jpg /outputs/reference.jpg --prompt 'Make the person in image 1 match the pose in image 2.' --output /outputs/edit.png
```

Score 50 [pose transfer](../../../../evaluation/pose_photo_transfer/) pairs with ImgEdit Judge.

```bash
python3 -m evaluation.pose_photo_transfer.evaluate_ascend910b --model anypose
```

# nhathoangfoto MatchingPose

MatchingPose transfers the pose of a mannequin to a portrait while retaining
the subject's identity. The rank-256 pose LoRA runs at weight 1 on BF16
FLUX.2 Klein Base 9B. Both references are resized to 512 × 512. Generation uses
20 steps at 512 × 512 with guidance 4. With sequential CPU offload, weights
move to the MLU as each layer runs.

The launcher downloads the pinned base and adapter into the shared Hugging
Face cache. Accept the base model terms and authenticate before the first run.
[Base model](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3)
· [Pose adapter](https://huggingface.co/nhathoangfoto/Flux.2-Klein-9B-MatchingPose/tree/ab4fd2aab6c66cac9ad9f8427d5d3bc5a54b51f1)

Put `face.jpg` and `pose.png` in the mounted output directory. Pass the
portrait first and the mannequin second.

```sh
bash tianyi/platforms/MLU_590/nhathoang_klein_9b_matching_pose/run.sh \
    --image /outputs/face.jpg /outputs/pose.png --seed 42 \
    --prompt "matchingpose9b, make the person in the first reference match the mannequin pose in the second reference, studio lighting" \
    --output /outputs/result.png
```

The evaluator downloads 50 Syn-Vis and Shisei pairs and scores the edits
with ImgEdit Judge. It uses the A100 input order, seeds 42–91, and pose
rubric. [Dataset and scoring details](../../../../evaluation/matching_pose/README.md)

```sh
python3 evaluation/matching_pose/evaluate_MLU590.py --model nhathoang_klein_9b_matching_pose
```

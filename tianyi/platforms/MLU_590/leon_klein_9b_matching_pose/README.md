# MatchingPose

MatchingPose transfers the pose of a mannequin to a portrait while retaining
the subject's identity. The rank-256 pose LoRA runs at weight 1 on BF16
FLUX.2 Klein Base 9B. Both references keep their native size. Generation uses
1024 × 1024, 28 sampling steps, and guidance 3.5. The MLU computes the forward
passes and holds each model component while it is active.

The launcher downloads the pinned base and adapter into the shared Hugging
Face cache. Accept the base model terms and authenticate before the first run.
[Base model](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3)
· [Pose adapter](https://huggingface.co/Leon1000/Flux.2-Klein-9B-MatchingPose/tree/76168237ad5b4d05a102569107eda5cb4d2781dd)

Pass the
portrait first and the mannequin second.

Example inputs · [portrait.jpg](../../../models/leon_klein_9b_matching_pose/portrait.jpg) · [mannequin.png](../../../models/leon_klein_9b_matching_pose/mannequin.png)

```sh
bash tianyi/platforms/MLU_590/leon_klein_9b_matching_pose/run.sh \
  --image /workspace/tianyi/models/leon_klein_9b_matching_pose/portrait.jpg \
          /workspace/tianyi/models/leon_klein_9b_matching_pose/mannequin.png \
  --seed 42 \
  --prompt 'matchingpose9b, match the pose of the mannequin in the second image.' \
  --output /outputs/result.png
```

The evaluator downloads 50 Syn-Vis and Shisei pairs and scores the edits
with ImgEdit Judge. It uses the A100 input order, seeds 42–91, and pose
rubric. [Dataset and scoring details](../../../../evaluation/matching_pose/README.md)

```sh
python3 evaluation/matching_pose/evaluate_MLU590.py --model leon_klein_9b_matching_pose
```

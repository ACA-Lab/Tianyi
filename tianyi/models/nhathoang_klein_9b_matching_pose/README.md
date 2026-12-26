# nhathoangfoto/Flux.2-Klein-9B-MatchingPose

The author resizes both RGB references to 512 × 512. The model uses sequential CPU offload and generates at 512 × 512 with 20 steps and guidance 4. The BF16 FLUX.2 Klein Base 9B pipeline activates the rank-256 pose adapter at weight 1 and uses a CPU generator. Access to the base requires accepting its terms on Hugging Face and logging in under the cache mounted by the launcher. [Pose adapter](https://huggingface.co/nhathoangfoto/Flux.2-Klein-9B-MatchingPose/tree/ab4fd2aab6c66cac9ad9f8427d5d3bc5a54b51f1) · [Base and access terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3)

Example inputs · [portrait.jpg](portrait.jpg) · [mannequin.png](mannequin.png)

```sh
bash tianyi/models/nhathoang_klein_9b_matching_pose/run.sh \
  --image /workspace/tianyi/models/nhathoang_klein_9b_matching_pose/portrait.jpg \
          /workspace/tianyi/models/nhathoang_klein_9b_matching_pose/mannequin.png \
  --prompt 'matchingpose9b, match the pose of the mannequin in the second image.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 -m evaluation.matching_pose.evaluate --model nhathoang_klein_9b_matching_pose
```

Run `M001337-edit-03` completed 50 portrait/mannequin pairs with one A100-SXM4-40GB, seeds 42–91 and a three-dimensional pose-transfer rubric. The Judge’s mean was **3.39/5 (0.678)**. [Inputs, scoring and dataset licenses](../../../evaluation/matching_pose/README.md)

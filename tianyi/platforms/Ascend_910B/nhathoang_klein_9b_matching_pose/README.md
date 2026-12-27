# Klein 9B Matching Pose on Ascend 910B

Use a portrait first and a mannequin pose second. The runner loads [Klein Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) and the [Matching Pose LoRA](https://huggingface.co/nhathoangfoto/Flux.2-Klein-9B-MatchingPose).

```bash
bash tianyi/platforms/Ascend_910B/nhathoang_klein_9b_matching_pose/run.sh --image /outputs/portrait.png /outputs/pose.webp --prompt 'matchingpose9b, make the person in the first reference match the mannequin pose in the second reference, studio lighting' --output /outputs/edit.png
python3 -m evaluation.matching_pose.evaluate_ascend910b --model nhathoang_klein_9b_matching_pose
```

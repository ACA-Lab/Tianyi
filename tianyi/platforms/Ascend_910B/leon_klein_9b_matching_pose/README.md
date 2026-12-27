# Leon1000 Klein 9B Matching Pose on Ascend 910B

Pass the portrait first and the mannequin pose second. Both keep their original size for the 1024 × 1024 edit. The runner loads [Klein Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) and the [Matching Pose LoRA](https://huggingface.co/Leon1000/Flux.2-Klein-9B-MatchingPose).

```bash
bash tianyi/platforms/Ascend_910B/leon_klein_9b_matching_pose/run.sh --image /outputs/portrait.png /outputs/pose.webp --prompt 'matchingpose9b, make the person in the first reference match the mannequin pose in the second reference, studio lighting' --output /outputs/edit.png
python3 -m evaluation.matching_pose.evaluate_ascend910b --model leon_klein_9b_matching_pose
```

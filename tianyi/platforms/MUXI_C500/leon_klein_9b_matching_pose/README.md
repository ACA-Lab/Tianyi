# Klein 9B MatchingPose on MetaX C500

MatchingPose uses the first image for the subject and the second for the desired pose. It runs the BF16 Klein Base 9B model with the rank-256 pose adapter at strength 1, 28 steps, guidance 3.5 and a CPU random generator. It keeps both reference images at their original sizes and generates a 1024 × 1024 output. Set `MUXI_RENDER_DEVICE` after building the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500). Accept the base model's terms on Hugging Face and authenticate before the first download. [Base weights](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3) · [Pose adapter](https://huggingface.co/Leon1000/Flux.2-Klein-9B-MatchingPose/tree/76168237ad5b4d05a102569107eda5cb4d2781dd)

```sh
tianyi/platforms/MUXI_C500/leon_klein_9b_matching_pose/run.sh \
  --image /outputs/portrait.png /outputs/pose.webp \
  --prompt 'matchingpose9b, make the person in the first reference match the mannequin pose in the second reference, studio lighting' \
  --seed 42 --output /outputs/matched.png
```

The evaluation runs the 50 synthetic portrait and mannequin pairs with seeds 42–91. [Inputs and scoring](../../../../evaluation/matching_pose/README.md)

```sh
python3 -m evaluation.matching_pose.evaluate_MUXIC500 --model leon_klein_9b_matching_pose
```

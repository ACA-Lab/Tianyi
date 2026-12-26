# FLUX.2 Klein 9B MatchingPose on MetaX C500

MatchingPose edits a portrait to follow the pose of a mannequin. The BF16 pipeline resizes both references to 512 × 512 and uses the same 20 denoising steps, guidance 4 and CPU seed as A100. The first run downloads the pinned [pose adapter](https://huggingface.co/nhathoangfoto/Flux.2-Klein-9B-MatchingPose/tree/ab4fd2aab6c66cac9ad9f8427d5d3bc5a54b51f1) and [Klein Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3). Set `HF_TOKEN` to a token with access to the base weights.

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/nhathoang_klein_9b_matching_pose/run.sh \
  --image /assets/portrait.png /assets/mannequin.webp \
  --prompt "matchingpose9b, make the person in the first reference match the mannequin pose in the second reference, studio lighting" \
  --seed 42 --output /outputs/posed.png
```

## Evaluation

```sh
python3 -m evaluation.matching_pose.evaluate_MUXIC500 --model nhathoang_klein_9b_matching_pose
```

The accepted C500 run scored **0.650** on the same 50 portrait and mannequin pairs as A100, which scored **0.678**. [MatchingPose evaluation](../../../../evaluation/matching_pose/README.md)

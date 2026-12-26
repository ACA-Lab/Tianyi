# Matching Pose

Each of the 50 pairs combines a Syn-Vis synthetic portrait with a Shisei front-view mannequin. The portrait comes from the first column of the shared Syn-Vis pairs, matched by position to the mannequin listed in `poses.json`. The first reference supplies identity and the second supplies the pose. Each generation receives the same pose-transfer instruction with seeds 42–91. Reto Wyss released the individual Syn-Vis images under CC0 and the dataset compilation under CC BY-SA 4.0. Shisei v0.4.1 releases the mannequin images under CC0. [Syn-Vis and license](https://huggingface.co/datasets/retowyss/Syn-Vis-v0/tree/100262732989e77f38cd831d70a376a93735006a) · [Shisei image license](https://github.com/wquguru/shisei/blob/26522a708c77088eda4631327b15d8d05f6281c0/LICENSE-images)

The Judge sees the portrait, mannequin and generated result in order, with the fixed pose-transfer rubric in `rubric.txt`. The rubric itself describes the required edit. The archived scoring prompt has no per-sample instruction placeholder. It scores prompt compliance, visual naturalness, and physical and detail integrity. The normalized score divides the mean by five. [Judge and aggregation](../imgedit/README.md)

## MetaX C500

Run the same 50 portrait and mannequin pairs on C500. [C500 inference setup](../../tianyi/platforms/MUXI_C500/nhathoang_klein_9b_matching_pose/README.md)

```sh
python3 -m evaluation.matching_pose.evaluate_MUXIC500 --model nhathoang_klein_9b_matching_pose
python3 -m evaluation.matching_pose.evaluate_MUXIC500 --model leon_klein_9b_matching_pose
```

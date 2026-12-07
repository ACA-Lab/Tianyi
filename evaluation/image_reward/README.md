# ImageReward preference accuracy

The official held-out split contains 466 prompts and 2,720 generated images. Each group supplies a human ranking for images generated from the same prompt. The evaluator downloads the authors’ labels and original images, scores each group with ImageReward and compares every pair. [Test labels](https://github.com/zai-org/ImageReward/blob/78f8051059b34fef8e0032ccb40561c23a2ddbbb/data/test.json) · [Test images](https://huggingface.co/zai-org/ImageReward/blob/5736be03b2652728fb87788c9797b0570450ab72/test_images.zip) · [Official scoring function](https://github.com/zai-org/ImageReward/blob/78f8051059b34fef8e0032ccb40561c23a2ddbbb/test.py)

```sh
# NVIDIA A100
python3 evaluation/image_reward/evaluate.py --model image_reward

# MetaX C500 with MUXI_RENDER_DEVICE set to the allocated render node
python3 -m evaluation.image_reward.evaluate_MUXIC500
```

A pair earns one point when the image with the lower human rank receives the higher reward. The scorer skips ties in the human rankings and counts tied model rewards as incorrect on comparable pairs. In the A100 run, 831 human ties were excluded and 18 comparable pairs had tied rewards. The output includes per-image rewards in their original order, per-group counts and the overall accuracy.

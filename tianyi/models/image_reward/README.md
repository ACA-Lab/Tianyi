# ImageReward

ImageReward predicts human preference for text-to-image outputs. It takes one image and its prompt and returns a scalar reward. Larger values indicate a better match. The launcher downloads the released checkpoint and BERT tokenizer. [Model and weights](https://huggingface.co/zai-org/ImageReward/tree/5736be03b2652728fb87788c9797b0570450ab72) · [Authors’ implementation](https://github.com/zai-org/ImageReward/tree/78f8051059b34fef8e0032ccb40561c23a2ddbbb)

Example input · [boat.jpg](boat.jpg)

```sh
bash tianyi/models/image_reward/run.sh --prompt "a wooden bench in a park" --image /workspace/tianyi/models/image_reward/boat.jpg
python3 evaluation/image_reward/evaluate.py --model image_reward
```

On one A100 the model agreed with human preference on 4,169 of 6,399 comparable pairs, giving **0.651508** accuracy. [Official test split and scoring](../../../evaluation/image_reward/README.md)

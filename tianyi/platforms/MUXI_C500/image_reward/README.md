# ImageReward on MetaX C500

ImageReward scores how well an image matches a prompt. It returns a scalar reward, with larger values indicating stronger preference. The launcher uses the authors' FP32 checkpoint and BERT tokenizer. [Published checkpoint](https://huggingface.co/zai-org/ImageReward/tree/5736be03b2652728fb87788c9797b0570450ab72)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. Put the input image in the host output directory.

```sh
bash tianyi/platforms/MUXI_C500/image_reward/run.sh --prompt "a boat on a lake" --image /outputs/boat.png
```

The [official test evaluation](../../../../evaluation/image_reward/README.md) ranks the images in 466 prompt groups. The archives record 4,168 of 6,399 comparable pairs correct on C500 and 4,169 on A100.

```sh
python3 -m evaluation.image_reward.evaluate_MUXIC500
```

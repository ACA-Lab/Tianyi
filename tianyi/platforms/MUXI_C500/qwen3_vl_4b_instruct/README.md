# Qwen3-VL 4B Instruct on MetaX C500

Qwen3-VL generates a text caption from an image. The C500 and A100 paths share the published checkpoint, BF16 inference, greedy decoding and a 512-token limit. [Hugging Face checkpoint](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17)

Build the shared C500 image, set `MUXI_RENDER_DEVICE` to the allocated render node, and put the source image under the directory mounted at `/outputs`. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/qwen3_vl_4b_instruct/run.sh --image /outputs/photo.jpg --output /outputs/caption.txt
```

The evaluation generates one caption for each of 25 COCO val2014 images. The archived CIDEr-D scores were 0.309856 on C500 and 0.299030 on A100. [Dataset and scoring](../../../../evaluation/coco_caption/README.md)

```sh
python3 -m evaluation.coco_caption.evaluate_MUXIC500 --model qwen3_vl_4b_instruct
```

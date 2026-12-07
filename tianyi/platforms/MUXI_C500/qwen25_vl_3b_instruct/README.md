# Qwen2.5-VL 3B Instruct on MetaX C500

Qwen2.5-VL generates a text caption from an image. The C500 and A100 paths share the published checkpoint, FP16 inference, greedy decoding and a 512-token limit. [Hugging Face checkpoint](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3)

Build the shared C500 image, set `MUXI_RENDER_DEVICE` to the allocated render node, and put the source image under the directory mounted at `/outputs`. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/qwen25_vl_3b_instruct/run.sh --image /outputs/photo.jpg --output /outputs/caption.txt
```

The evaluation generates one caption for each of 25 COCO val2014 images. The archived CIDEr-D scores were 0.858614 on C500 and 0.861716 on A100. [Dataset and scoring](../../../../evaluation/coco_caption/README.md)

```sh
python3 -m evaluation.coco_caption.evaluate_MUXIC500 --model qwen25_vl_3b_instruct
```

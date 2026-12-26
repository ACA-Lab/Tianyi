# IP-Adapter-Instruct on MLU590

[IP-Adapter-Instruct](https://github.com/unity-research/IP-Adapter-Instruct) edits an image from a written instruction. The SDK passes the instruction as the query and supplies the target caption. The [A100 configuration](../../../models/ip_adapter_instruct/config.json) uses SDXL in FP16 with 30 DDIM steps.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads SDXL, the CLIP image encoder and the adapter from Hugging Face.

Example input · [room.jpg](../../../models/ip_adapter_instruct/room.jpg)

```sh
bash tianyi/platforms/MLU_590/ip_adapter_instruct/run.sh \
  --image /workspace/tianyi/models/ip_adapter_instruct/room.jpg \
  --prompt 'Change the wall color to blue' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

[ImgEdit50](../../../../evaluation/imgedit/README.md) runs 50 edits at 1024 × 1024 with seeds 42–91. ImgEdit Judge scores the edits on MLU590. The benchmark divides the mean score by five.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model ip_adapter_instruct
```

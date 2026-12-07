# SDXL T2I-Adapter PiDiNet

The [sketch adapter](https://huggingface.co/TencentARC/t2i-adapter-sketch-sdxl-1.0)
generates an image from a text prompt and edges detected in a reference photo.
Both platforms run PiDiNet on CPU. SDXL generates a 1024 × 1024 image in FP16
using 20 steps, guidance 5 and adapter strength 0.8.

```sh
bash tianyi/platforms/MLU_590/t2i_adapter_pidinet_sdxl/run.sh \
    --image /outputs/reference.jpg --prompt "a photo of a bench" --seed 42 \
    --output /outputs/bench.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model t2i_adapter_pidinet_sdxl
```

GenEval builds the 100 reference conditions from the public COCO val2014 images.

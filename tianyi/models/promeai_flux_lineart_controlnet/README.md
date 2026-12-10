# PromeAI FLUX Lineart ControlNet

Generate an image from a caption and a white-on-black line map. The A100 run used BF16, 28 steps, guidance 3.5 and ControlNet scale 0.6. Each output uses its condition's width and height. [Checkpoint and example](https://huggingface.co/promeai/FLUX.1-controlnet-lineart-promeai/tree/912c5b6543db8dcf30c4e2426a5ebdc37fadb771)

Example input · [lineart.png](lineart.png)

```bash
bash tianyi/models/promeai_flux_lineart_controlnet/run.sh --image /workspace/tianyi/models/promeai_flux_lineart_controlnet/lineart.png \
    --prompt "A wooden bench in a park" --seed 44 --output /outputs/bicycle.png
```

```bash
python3 evaluation/coco_pidinet_lineart/evaluate.py
```

The evaluation derives 100 condition maps from COCO val2014 photographs and crop composites, using PiDiNet and the first 100 GenEval prompts. It extracts edges from each generated image with the same detector and measures overlap within eight Euclidean pixels. The archived mean F1 was **0.89140629**. [COCO](https://cocodataset.org/#download) · [PiDiNet checkpoint](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96)

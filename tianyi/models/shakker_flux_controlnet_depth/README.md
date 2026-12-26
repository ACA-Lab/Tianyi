# Shakker FLUX.1-dev Depth ControlNet on A100

[Shakker FLUX.1-dev Depth ControlNet](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Depth/tree/2fdfbcf28432e544b41151b1064a1666fd0d5b47) uses a depth map to guide the layout of a generated image. DPT Hybrid MiDaS estimates depth from the input photo. The BF16 pipeline uses 24 steps at 512 × 512, guidance 3.5 and ControlNet strength 0.5.

## Inference

The launcher downloads FLUX.1-dev from ModelScope and the ControlNet and MiDaS weights from Hugging Face.

Example input · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/shakker_flux_controlnet_depth/run.sh --image /workspace/tianyi/models/shakker_flux_controlnet_depth/bench.jpg \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_flux_controlnet_depth/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts with seeds 42–141. The score averages accuracy on 80 single-object prompts and 20 two-object prompts. The [COCO inputs](../../../evaluation/geneval/coco_val2014.jsonl) include 93 photos and seven composites.

To reuse the same depth maps on both hosts, add the path of each depth PNG as `depth_map` in the corresponding JSONL row and pass that file to `run.sh --requests`.

```sh
python3 evaluation/geneval/evaluate.py --model shakker_flux_controlnet_depth
```

# STream3R

Predict dense depth, world points, camera pose encodings and confidences from successive RGB frames in causal mode. The original evaluation used two views on one A100. [Checkpoint](https://huggingface.co/yslan/STream3R/tree/0af188b4c6cc7b393cc0066a23593e1f62789319) · [Author source and noncommercial license](https://github.com/NIRVANALAN/STream3R/tree/7bdca8cf7ec206ff8b08c0941ad8286d72087d4f)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```sh
bash tianyi/models/stream3r/run.sh --images /workspace/tianyi/models/stream3r/kitchen-00.jpg /workspace/tianyi/models/stream3r/kitchen-08.jpg --output /outputs/geometry.npz
python3 evaluation/seven_scenes_depth/evaluate.py --model stream3r
```

The mean per-frame median-scale-aligned AbsRel was **0.07696851715445518** for Chess test sequence 03, frames 0 and 10. [Evaluation](../../../evaluation/seven_scenes_depth/README.md)

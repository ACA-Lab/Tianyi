# Holo360D panorama depth

```sh
python3 evaluation/holo360d_depth/evaluate.py --model dreamcube
```

This evaluation uses three timestamp-matched RGB and mesh-depth panoramas from Holo360D test scene `Indoor_001`. It downloads the six selected files by byte range from the public archive. Only the observed front 90° face and the six fixed directional prompts condition the model. Missing depths in the conditioning image are filled from the nearest valid pixel. [Dataset](https://huggingface.co/datasets/ouou123/Holo360D/tree/1830410720d9dc14e9c3a2a37ecaecaa27be43bf) · [Selected frames](frames.json)

The scorer converts predicted Z-depth to radial meters and resizes to 256 × 256. It mirrors the right and back target faces horizontally and the upper face vertically to match the author's orientation. It scores right, back, left, upper and lower faces wherever the target is finite and lies between 0.1 and 80 meters. Negative predictions retain their original values. AbsRel and RMSE pool pixels within each panorama and give all three panoramas equal weight. Generated faces, depths and per-face scores are saved under `outputs/dreamcube/holo360d_depth/`.

On MetaX C500, use the shared C500 image. The same scorer gave AbsRel **3.29675**
for C500 outputs and **3.29143** for A100 outputs.

```sh
python3 -m evaluation.holo360d_depth.evaluate_MUXIC500 --model dreamcube
```

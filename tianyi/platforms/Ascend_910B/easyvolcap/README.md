# EasyVolcap ENeRFi on Ascend 910B

For a prepared scene, put the three source cameras first and the target at index 3. The launcher downloads the [DTU checkpoint](https://huggingface.co/dylanebert/EasyVolcap).

```bash
bash tianyi/platforms/Ascend_910B/easyvolcap/run.sh --scene /workspace/prepared_scene
```

The [DTU evaluation](../../../../evaluation/easyvolcap_dtu/) downloads the images, cameras and depth maps for scan 103. It scores the float render of view 23 at 128 × 160.

```bash
python3 -m evaluation.easyvolcap_dtu.evaluate_ascend910b
```

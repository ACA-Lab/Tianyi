# EasyVolcap ENeRFi

Render a target camera from three nearby source views on one A100. Supply a prepared EasyVolcap scene with the source cameras first and the target camera at index 3. The launcher downloads the pinned ENeRFi DTU checkpoint and writes a PNG and the unquantized render arrays. [Official code](https://github.com/zju3dv/EasyVolcap/tree/c8410c7d41b813a4fdc08fd38e47a4e5f4046656) · [Checkpoint](https://huggingface.co/dylanebert/EasyVolcap/tree/b49fa530f4dcde8de53b3e8295773bbf173ec5ca)

```bash
tianyi/models/easyvolcap/run.sh --scene /workspace/prepared_scene
```

[DTU evaluation and dataset preparation](../../../evaluation/easyvolcap_dtu/)

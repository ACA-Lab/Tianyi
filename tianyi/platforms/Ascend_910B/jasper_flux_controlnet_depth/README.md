# Jasper FLUX Depth ControlNet on Ascend 910B

Save a photo as `outputs/input.jpg`. [MiDaS](https://huggingface.co/Intel/dpt-hybrid-midas) estimates depth on CPU. [Jasper ControlNet](https://huggingface.co/jasperai/Flux.1-dev-Controlnet-Depth) guides [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) on the NPU.

```bash
bash tianyi/platforms/Ascend_910B/jasper_flux_controlnet_depth/run.sh --image /outputs/input.jpg --prompt 'A stone bridge at sunset' --seed 42 --output /outputs/bridge.png
```

Evaluate 100 [GenEval prompts](../../../../evaluation/geneval/) with COCO val2014 reference images.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model jasper_flux_controlnet_depth
```

# MiDaS T2I-Adapter for SDXL on MLU590

The [TencentARC adapter](https://huggingface.co/TencentARC/t2i-adapter-depth-midas-sdxl-1.0/tree/c3307da33f4e7f0f9b30a92c3161c75897cff190) guides SDXL with a depth map from a reference photo. A text prompt supplies the subject. The [shared configuration](../../../models/t2i_adapter_midas_sdxl/config.json) uses 20 Euler steps, guidance 5 and adapter scale 0.8 at 1024 × 1024.

## Inference

The first run downloads SDXL, the adapter and [DPT Hybrid MiDaS](https://huggingface.co/Intel/dpt-hybrid-midas) from Hugging Face. For new photos the MLU computes the depth map before sampling.

Example input · [bench.jpg](../../../models/t2i_adapter_midas_sdxl/bench.jpg)

```sh
bash tianyi/platforms/MLU_590/t2i_adapter_midas_sdxl/run.sh \
  --image /workspace/tianyi/models/t2i_adapter_midas_sdxl/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

## Evaluation

To use the same depth maps on both platforms, prepare the [100 COCO references](../../../../evaluation/geneval/coco_val2014.jsonl) once on A100. Share `$HF_HOME/tianyi/midas-dpt` with the MLU host.

```sh
bash scripts/run_a100.sh a100-cu124-py310 python3 -m evaluation.geneval.prepare_midas
```

GenEval generates 100 images on MLU590 and scores them on the CPU. The mean category accuracy was 0.65625 on MLU590 and 0.64375 on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model t2i_adapter_midas_sdxl
```

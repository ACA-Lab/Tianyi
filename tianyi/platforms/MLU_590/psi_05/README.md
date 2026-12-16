# PSI-0.5 on MLU590

PSI predicts the next frame from an image and a camera movement. The launcher downloads the [checkpoint, codecs and model code](https://huggingface.co/StanfordNeuroAILab/psi0_5/tree/a2e2408f984ab4a250c6154a9e633595e4062617) from Hugging Face. It follows the same [five camera movements](../../../models/psi_05/config.json) as the A100 run.

## Inference

The input is resized to 512 × 512. The BF16 predictor samples RGB tokens with top-k 1000 and top-p 0.9. The output contains the input and five predicted frames at 5 fps.

```sh
bash tianyi/platforms/MLU_590/psi_05/run.sh --image /outputs/source.jpg --seed 42 --output /outputs/psi.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 reference images with seeds 42–56. Captions are used only for scoring. The mean across ten dimensions was **0.708403** on MLU590 and **0.734265** on A100.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model psi_05
```

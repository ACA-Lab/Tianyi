# Singularity LTX-2.3 OmniCine V1

The distilled LTX-2.3 workflow applies OmniCine V1 at weight 0.7 to 1,632 targets. It keeps the original prompts and unloads the denoiser before tiled VAE decoding on the GPU. [Publisher weights](https://huggingface.co/WarmBloodAban/Singularity-LTX-2.3_OmniCine_V1/tree/8ea615dc49e6ea6637be6557b188f76c0ee6ef14) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/singularity_ltx23_omnicine/run.sh --image /workspace/tianyi/models/singularity_ltx23_omnicine/bear.jpg --prompt 'a bear in the water' --seed 42 --output /outputs/singularity_ltx23_omnicine/sample.mp4
```

Run `M002224-i2v15-01` scored all 15 videos with 33 frames at 512 × 896 and 24 fps. The mean over 10 VBench dimensions was **0.752730**. [Frozen inputs and evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model singularity_ltx23_omnicine
```

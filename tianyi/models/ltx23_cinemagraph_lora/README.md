# LTX-2.3 Cinemagraph LoRA

The two-stage graph uses the Cinemagraph adapter at strength 3, the distilled adapter at 0.5 and the 2× latent upscaler. Its stages take eight and three steps. The second stage uses the first-stage seed plus one. The archived scoring inputs use the silent H.264 stream rendered before the audio mux. [Publisher weights](https://huggingface.co/Lightricks/LTX-2.3-22b-LoRA-Cinemagraph/tree/5221f961e661777132ede7aa25a8750f5f6e5ada) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltx23_cinemagraph_lora/run.sh --image /workspace/tianyi/models/ltx23_cinemagraph_lora/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltx23_cinemagraph_lora/sample.mp4
```

Run `M001110-cinemagraph-i2v15-20261124` scored one 25-frame video per image for all 15 frozen pairs at 704 × 512 and 24 fps. Its VBench-I2V proxy score averaged **0.722062** across ten dimensions. [Dataset and evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltx23_cinemagraph_lora
```

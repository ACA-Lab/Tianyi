# Wan2.1 LongCat step 1000

The step-1000 LoRA applies at weight 1 to the BF16 Wan2.1 1.3B transformer. The sampler offloads the pipeline to CPU between components and uses a seeded CPU generator. The evaluation used 50 steps, guidance 4.5 and 832 × 480 video at 16 fps. [Checkpoint](https://huggingface.co/lightx2v/Wan2.1-T2V-1.3B-longcat-step1000/tree/c6b89d290401bba9587d532723544678c92f691e) · [Base model](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b)

```sh
bash tianyi/models/wan21_longcat_step1000/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_longcat_step1000/sample.mp4
```

Run `M001133-t2v-05` produced 15 decodable videos of 81 frames each. Its mean over the 16 VBench dimensions was **0.684474**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan21_longcat_step1000
```

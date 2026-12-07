# URSA-1.7B-FSQ320

URSA generates video from text using a discrete video tokenizer and the
Kinetic Optimal scheduler. Both platforms run the published weights in FP16
for 50 steps with guidance 7 and produce 49 frames at 512 × 320 and 12 fps.
C500 reconstructs the A100 initial codebook indices from the same seed and
keeps the generator progression of the accepted C500 run.
[Published weights](https://huggingface.co/BAAI/URSA-1.7B-FSQ320/tree/2e144d3898adc01b1767030108fedacf571ee52b)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated card's
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/ursa_17b_fsq320/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/ursa_17b_fsq320/sample.mp4
```

The CPU evaluator scores the 15 frozen prompts across 16 VBench dimensions.
The archived scores were 0.721858 on C500 and 0.746380 on A100.
[Dataset and evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ursa_17b_fsq320
```

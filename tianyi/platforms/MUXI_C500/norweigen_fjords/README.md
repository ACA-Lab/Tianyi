# Norweigen Fjords on MetaX C500

Norweigen Fjords is a Stable Diffusion checkpoint for generating fjord landscapes.
The C500 launcher shares the A100 weights and inference code. Both use
FP16, 512 × 512 output, 50 PNDM steps, guidance 7.5 and a CPU noise generator.
[Published checkpoint](https://huggingface.co/StatsGary/norweigen-fjords-fjords/tree/c96149737874fafe32214788a63284c094c05048)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/norweigen_fjords/run.sh \
  --prompt 'a photograph of a Norwegian fjord at sunrise' --seed 42 \
  --output /outputs/norweigen_fjords/fjord.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.63125** and A100 scored **0.60625**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model norweigen_fjords
```

# Shiba Dog on MetaX C500

Shiba Dog is a Stable Diffusion checkpoint for generating images of Shiba Inu dogs. C500 shares the A100 pipeline and the same published FP16 components.
Both platforms use 512 × 512 images, 50 PNDM steps, guidance 7.5 and a CPU random generator.
[Published checkpoint](https://huggingface.co/ashiqabdulkhader/shiba-dog/tree/054df998788d366a9f0f8e674d8f277d422f972c)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/shiba_dog/run.sh \
  --prompt 'a photo of a Shiba Inu' --seed 42 \
  --output /outputs/shiba_dog/sample.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.64375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shiba_dog
```

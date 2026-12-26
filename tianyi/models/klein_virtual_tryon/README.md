# FLUX.2 Klein 9B virtual try-on

The adapter uses the BF16 Klein **base** 9B pipeline with sequential CPU offload on one A100. It reads three RGB photographs in order (person, top and bottom), with the recorded TRYON instruction for each outfit (23 distinct instructions across 50 rows). The native scheduler uses 28 steps, guidance 2.5 and a CUDA generator for a 768 × 1024 output. The Diffusers adapter is named `tryon` and uses scale 1.0. Access to the base model requires accepting its Hugging Face terms and providing an authorized token. [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3) · [Adapter revision](https://huggingface.co/fal/flux-klein-9b-virtual-tryon-lora/tree/8b078b15c6d958ce48892b9ef31b66aa7587d792)

Example inputs · [mannequin.png](mannequin.png) · [shirt.png](shirt.png) · [jeans.png](jeans.png)

```sh
bash tianyi/models/klein_virtual_tryon/run.sh \
  --image /workspace/tianyi/models/klein_virtual_tryon/mannequin.png \
          /workspace/tianyi/models/klein_virtual_tryon/shirt.png \
          /workspace/tianyi/models/klein_virtual_tryon/jeans.png \
  --prompt 'TRYON the top and pants in the second and third images on the person in the first image.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```bash
python3 evaluation/fashion_tb/evaluate.py --model klein_virtual_tryon
```

Archived run `M000629-edit-04` scored **3.37/5 (0.674)** over all 50 unpaired outfits. The reported mean includes 17 responses that violated the Judge’s score-order instruction. [Fashion-TB evaluation](../../../evaluation/fashion_tb/README.md)

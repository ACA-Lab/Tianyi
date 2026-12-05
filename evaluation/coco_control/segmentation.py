"""UperNet ADE20K pseudo-segmentation and per-image class agreement."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, UperNetForSemanticSegmentation

MODEL = "openmmlab/upernet-convnext-small"
REVISION = "550b68d291f9a7e4874065c6eec0676b2ba821e6"


def mean_iou(reference, prediction):
    classes = np.union1d(reference, prediction)
    ious = []
    for value in classes:
        source, generated = reference == value, prediction == value
        ious.append(float((source & generated).sum() / (source | generated).sum()))
    return {
        "classes": classes.tolist(),
        "class_ious": ious,
        "score": sum(ious) / len(ious),
    }


class SemanticSegmentation:
    def __init__(self, *, device="cuda:0", use_fast=None, min_output_std=None):
        self.device = device
        self.min_output_std = min_output_std
        self.processor = AutoImageProcessor.from_pretrained(
            MODEL, revision=REVISION, use_fast=use_fast
        )
        self.model = (
            UperNetForSemanticSegmentation.from_pretrained(
                MODEL, revision=REVISION, use_safetensors=False
            )
            .to(device)
            .eval()
        )
        file = Path(__file__).with_name("ade20k_palette.json")
        self.palette = np.asarray(json.loads(file.read_text()), dtype="uint8")

    @torch.inference_mode()
    def predict(self, image):
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        output = self.model(**inputs)
        labels = self.processor.post_process_semantic_segmentation(
            output, target_sizes=[(512, 512)]
        )[0]
        return labels.cpu().numpy().astype("uint8")

    def prepare(self, image, _seed, target):
        labels = self.predict(image.resize((512, 512), Image.Resampling.BILINEAR))
        Image.fromarray(self.palette[labels]).save(target)
        np.save(target.with_suffix(".npy"), labels)

    def score(self, condition_path, generated):
        if (
            self.min_output_std is not None
            and np.asarray(generated).std() < self.min_output_std
        ):
            raise ValueError(f"Near-constant generated image for {condition_path.name}")
        return mean_iou(
            np.load(condition_path.with_suffix(".npy")), self.predict(generated)
        )

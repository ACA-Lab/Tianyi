"""Load the two XPose embedding tensors saved with CUDA storage tags."""

import io
import pickle

import torch


def load_storage(data):
    return torch.load(io.BytesIO(data), map_location="mlu:0", weights_only=True)


class EmbeddingReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return load_storage
        return super().find_class(module, name)


def load_embeddings(stream):
    return EmbeddingReader(stream).load()

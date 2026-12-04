"""Console progress for the author's headless MagicQuill sampler."""

from tqdm.auto import tqdm


class Progress:
    def tqdm(self, iterable):
        return tqdm(iterable)

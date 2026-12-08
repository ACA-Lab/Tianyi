"""Sample the HuggingNFT CryptoPunks generator on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.huggingnft_cryptopunks.infer",
        run_name="__main__",
        alter_sys=True,
    )

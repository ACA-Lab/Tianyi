"""Score a text continuation with LLaMA-Mesh on MetaX C500."""

from tianyi.models.continuation_likelihood import main
from tianyi.models.llama_mesh.infer import load

if __name__ == "__main__":
    main(load)

"""Run Flex.1-alpha-Redux on MetaX C500."""

import torch

from tianyi.models.flex_1_alpha_redux.infer import main

if __name__ == "__main__":
    with torch.no_grad():
        main()

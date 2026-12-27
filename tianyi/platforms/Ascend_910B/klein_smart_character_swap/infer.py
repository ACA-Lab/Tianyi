from tianyi.models.klein_smart_character_swap.infer import edit
from tianyi.platforms.Ascend_910B.klein import main_pair

if __name__ == "__main__":
    main_pair(
        "klein_smart_character_swap",
        "Transfer the identity in the first photo to the person in the second.",
        edit_fn=edit,
    )

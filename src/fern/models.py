"""Lightweight CLIP model catalog shared by CLI and embedding engine."""

AVAILABLE_MODELS = [
    "openai/clip-vit-base-patch32",
    "openai/clip-vit-base-patch16",
    "openai/clip-vit-large-patch14",
    "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
    "laion/CLIP-ViT-B-16-laion2B-s34B-b88K",
    "laion/CLIP-ViT-L-14-laion2B-s32B-b82K",
    "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
    "laion/CLIP-ViT-g-14-laion2B-s12B-b42K",
]

DEFAULT_MODEL = "laion/CLIP-ViT-L-14-laion2B-s32B-b82K"


def list_available_models() -> None:
    """Print available models and exit."""
    from fern.terminal import print_models

    print_models(AVAILABLE_MODELS, DEFAULT_MODEL)

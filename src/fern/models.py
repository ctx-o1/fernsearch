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
    print("Available CLIP models:")
    print()
    print(f"  {'Model':<60} {'Type':<10}")
    print("  " + "-" * 70)
    for model in AVAILABLE_MODELS:
        model_type = "OpenAI" if model.startswith("openai/") else "LAION"
        print(f"  {model:<60} {model_type:<10}")
    print()
    print("Examples:")
    print("  fern embed /path/to/images              # Index images")
    print("  fern search 'red car'                   # Search after indexing")
    print("  fern search sunset --top-k 20           # Search with more results")

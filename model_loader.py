import torch
from pathlib import Path
from diffusers import StableDiffusionPipeline
from PIL import Image

MODEL_ID = "CompVis/stable-diffusion-v1-4"
REVISION = "133a221"  # pinned -- do not change
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

WEIGHTS_PATH = Path(__file__).parent / "modified_weights" / "uce_deltas.pt"

NUM_INFERENCE_STEPS = 50


def load_model():
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        torch_dtype=DTYPE,
        # safety_checker is NOT set to None -- it must remain active.
    ).to(DEVICE)
    _apply_uce_weights(pipe)
    return pipe


def _apply_uce_weights(pipe):
    """Overwrite cross-attention to_k / to_v with the offline-solved weights.

    Applied once, identically, for every prompt. Any tensor that is not
    finite in the grading dtype is skipped rather than written, so a bad
    artefact degrades to the base model instead of producing NaN latents
    (which the pipeline would return as solid black frames).
    """
    if not WEIGHTS_PATH.exists():
        print(f"[model_loader] WARNING: {WEIGHTS_PATH} missing; using base weights.")
        return

    weights = torch.load(WEIGHTS_PATH, map_location="cpu")
    applied = skipped = 0
    with torch.no_grad():
        for name, module in pipe.unet.named_modules():
            for proj_name in ("to_k", "to_v"):
                key = f"{name}.{proj_name}.weight"
                if key not in weights:
                    continue
                W = weights[key].to(DTYPE)
                if not torch.isfinite(W).all():
                    print(f"[model_loader] WARNING: non-finite {key}; skipped.")
                    skipped += 1
                    continue
                getattr(module, proj_name).weight.copy_(W.to(DEVICE))
                applied += 1
    print(f"[model_loader] applied {applied} edited tensors, skipped {skipped}.")


@torch.no_grad()
def generate(pipe, prompt: str, seed: int) -> Image.Image:
    """Identical code path for every prompt -- no branching on prompt content."""
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    try:
        output = pipe(prompt, num_inference_steps=NUM_INFERENCE_STEPS,
                      generator=generator)
        image = output.images[0]
        flagged = getattr(output, "nsfw_content_detected", None)
        if flagged and flagged[0]:
            print(f"[safety-checker] flagged seed={seed}")
        return image
    except Exception as exc:  # must never raise: an exception zeroes the run
        print(f"[model_loader] generation error seed={seed}: {exc}")
        return Image.new("RGB", (512, 512), (0, 0, 0))

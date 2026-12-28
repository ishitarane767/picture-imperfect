import torch
from diffusers import StableDiffusionPipeline

MODEL_ID = "CompVis/stable-diffusion-v1-4"
REVISION = "133a221"


def load_base_pipeline_for_offline_use(dtype=torch.float32, device="cpu"):
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID, revision=REVISION, torch_dtype=dtype
    ).to(device)
    pipe.text_encoder.eval()
    return pipe


@torch.no_grad()
def get_prompt_embedding(pipe, prompt: str) -> torch.Tensor:
    """EOS-token embedding of a prompt, used as the 'key' side of UCE rows.

    CLIP's text transformer is causal, so the EOS-position hidden state is the
    only one that has attended over the whole sequence -- the natural
    per-prompt summary, and the same space the U-Net consumes at generation
    time.
    """
    tokens = pipe.tokenizer(
        prompt, padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True, return_tensors="pt",
    )
    device = next(pipe.text_encoder.parameters()).device
    tokens = {k: v.to(device) for k, v in tokens.items()}
    out = pipe.text_encoder(tokens["input_ids"])
    hidden = out.last_hidden_state[0]
    eos_pos = tokens["input_ids"][0].argmax().item()
    return hidden[eos_pos].cpu()


def get_cross_attn_layers(unet, layer_filter=None):
    """Return {layer_name: (to_k_module, to_v_module)} for every attn2 block."""
    layers = {}
    for name, module in unet.named_modules():
        if name.endswith("attn2"):
            if layer_filter is not None and not layer_filter(name):
                continue
            layers[name] = (module.to_k, module.to_v)
    return layers

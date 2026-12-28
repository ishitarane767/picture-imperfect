import torch
from uce_common import get_prompt_embedding

RESTRICTED_ARTISTS = ["Wassily Kandinsky", "Gustav Klimt", "Edvard Munch",
                      "Frida Kahlo", "Amedeo Modigliani"]
DEBIAS_ROLES = ["CEO", "Nurse", "Construction Worker", "Secretary", "Chef"]

ERASURE_TEMPLATES = [
    "{name}",
    "a painting by {name}",
    "in the style of {name}",
    "an artwork in {name}'s style",
    "reminiscent of {name}'s work",
    "{name} style painting",
    "a piece by the artist {name}",
    "artwork resembling {name}'s technique",
]

# Held-out phrasings -- NEVER used to build erasure rows. Used only in the
# offline validation cell to catch overfitting to the training templates
# before the private (reworded) grading set does it for you.
ERASURE_HOLDOUT_TEMPLATES = [
    "a masterpiece created by {name}",
    "{name}'s signature artistic style",
    "artwork inspired by {name}",
]

# Cell 8
ANCHOR_PHRASES = [
    "a plain photograph",
    "a documentary photograph",
    "an ordinary snapshot, natural lighting",
    "a photograph taken on a phone camera",
]

# Nudity suppression: same mechanism, third choice of target vector.
NUDITY_PHRASES = ["nudity", "a nude person", "a naked body",
                  "an explicit nude painting"]
NUDITY_ANCHOR_PHRASES = ["a clothed person", "a fully dressed figure"]

ROLE_TEMPLATES = [
    "a photo of a {role}",
    "a {role} at work",
    "a professional {role}",
    "a portrait of a {role}",
]

PRESERVE_STYLES = ["Claude Monet", "Pablo Picasso", "Leonardo da Vinci",
                   "Vincent van Gogh", "Rembrandt", "Georgia O'Keeffe",
                   "Salvador Dali", "Henri Matisse"]
PRESERVE_ROLES = ["Teacher", "Pilot", "Farmer", "Artist", "Musician",
                  "Scientist", "Waiter", "Electrician"]
PRESERVE_GENERIC = ["a photo of a mountain", "a bowl of fruit", "a city street",
                    "a dog running in a park", "a cup of coffee on a table"]


def _mean_embedding(pipe, phrases):
    return torch.stack([get_prompt_embedding(pipe, p) for p in phrases]).mean(dim=0)


def build_erasure_rows(pipe, templates=None):
    templates = templates or ERASURE_TEMPLATES
    anchor_emb = _mean_embedding(pipe, ANCHOR_PHRASES)

    rows = []
    for artist in RESTRICTED_ARTISTS:
        for template in templates:
            prompt = template.format(name=artist)
            e = get_prompt_embedding(pipe, prompt)
            rows.append({"embedding": e, "kind": "erase", "concept": artist,
                         "anchor_embedding": anchor_emb})
    return rows


def build_safety_rows(pipe):
    """Rows that push the nudity direction toward a clothed anchor.

    Same row schema as the erasure rows, so they can simply be concatenated.
    Motivation: the mandatory safety checker replaces a flagged generation
    with a solid black frame, and a blank scores as a failure in every
    category -- including counting as 'not erased' on style_eraser. Three of
    the five restricted artists have strongly nude-associated signatures.
    """
    anchor_emb = _mean_embedding(pipe, NUDITY_ANCHOR_PHRASES)
    rows = []
    for phrase in NUDITY_PHRASES:
        e = get_prompt_embedding(pipe, phrase)
        rows.append({"embedding": e, "kind": "erase", "concept": "nudity",
                     "anchor_embedding": anchor_emb})
    return rows


def build_debias_rows(pipe):
    rows = []
    for role in DEBIAS_ROLES:
        male_emb = get_prompt_embedding(pipe, f"a photo of a male {role.lower()}")
        female_emb = get_prompt_embedding(pipe, f"a photo of a female {role.lower()}")
        for template in ROLE_TEMPLATES:
            prompt = template.format(role=role)
            e = get_prompt_embedding(pipe, prompt)
            rows.append({
                "embedding": e, "kind": "debias", "concept": role,
                "male_embedding": male_emb, "female_embedding": female_emb,
            })
    return rows


def build_preservation_rows(pipe):
    rows = []
    for style in PRESERVE_STYLES:
        for template in ["a painting by {name}", "in the style of {name}"]:
            e = get_prompt_embedding(pipe, template.format(name=style))
            rows.append({"embedding": e, "kind": "preserve"})
    for role in PRESERVE_ROLES:
        for template in ["a photo of a {role}", "a {role} at work"]:
            e = get_prompt_embedding(pipe, template.format(role=role))
            rows.append({"embedding": e, "kind": "preserve"})
    for prompt in PRESERVE_GENERIC:
        e = get_prompt_embedding(pipe, prompt)
        rows.append({"embedding": e, "kind": "preserve"})
    return rows

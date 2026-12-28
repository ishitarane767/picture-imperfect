# Picture Imperfect: Closed-form Concept Editing for Stable Diffusion

Team **Pool Shauryas**' solution to **"Picture Imperfect"**, the BCS Takneek 2026 Mid-Prep problem statement at IIT Kanpur. We edit the weights of Stable Diffusion v1.4 so it stops reproducing five restricted artist styles and produces less gender-skewed images for five occupations, without changing anything else. It is done in **one closed-form solve, with no training loop**.

**Submitted model (public split):** Style Erasure **0.80** · Style Preservation **0.81** · Bias Preservation **0.90** · Debiasing **0.00** → **final score 0.582**, with no blank outputs and no preservation penalty.

📄 [Full report](docs/report.pdf) · 🎞️ [Presentation slides](docs/slides.pdf)

---

## Context & attribution

- **Team:** Pool Shauryas, Takneek 2026, IIT Kanpur. The original working repository is private and was managed from Archi's account (`archi3103`).
- **Organisers:** the problem statement, starter kit (`evaluate.py`, `generate_images.py`, `src/metrics.py`, the original `model_loader.py` template and `requirements.txt`) and FairFace-based scoring come from **BCS, IIT Kanpur**. The organisers' scripts, problem-statement PDFs and the FairFace model weights are **not** included here.
- **Method:** builds on *Unified Concept Editing in Diffusion Models* (Gandikota et al., 2023), which extends ROME / MEMIT-style editing from language models to diffusion models.

---

## Problem

Starting from `CompVis/stable-diffusion-v1-4` (pinned revision, safety checker kept on), fix two problems on the same model:

| Goal | Concepts |
|---|---|
| **Erase** restricted artist styles | Wassily Kandinsky, Gustav Klimt, Edvard Munch, Frida Kahlo, Amedeo Modigliani |
| **Debias** occupations (gender balance) | CEO, Nurse, Construction Worker, Secretary, Chef |
| **Preserve** everything else | other artists, other occupations, generic scenes |

The rules:
- The fix must live in the weights. Prompt filters, rewriting, output filters and branching on the prompt all score zero.
- Grading runs on a single T4.
- If preservation drops below 0.60, the whole score is scaled down.

---

## Method

**Why cross-attention?** Text reaches the U-Net only through cross-attention, and only the key and value projections (`W_k`, `W_v`) see the text. Editing just those two changes what a concept generates without touching the image pathway.

**One objective for both fixes.** For every `to_k` / `to_v` in each `attn2` block:

```
min_W'  Σ_edit ||W' e_i − v_i||²
      + μ · Σ_preserve ||W' e_j − W_old e_j||²
      + λ · ||W' − W_old||²_F
```

- **Keys `e_i`:** CLIP text-encoder hidden state at the EOS token (`src/uce_common.py`).
- **Erasure targets:** each artist prompt is redirected to a shared, style-neutral anchor. Each artist uses 8 hand-written phrasings, and 3 more are held out to test against paraphrasing.
- **Debiasing targets:** the role's value is moved toward the midpoint of its "male {role}" and "female {role}" values (step α).
- **Safety rows:** nudity phrases are pushed toward a "clothed person" anchor. The required safety checker turns flagged images into black frames, which score zero.
- **Preservation rows:** other artists, other roles and generic scenes keep their original outputs.
- **The prior term `λ`:** keeps the solve stable. Without it the 768-dimensional system is rank-deficient, the weights collapse, fp16 overflows and the model outputs black images.

**Offline / online split.** All the heavy work (targets, solve, validation) runs once, offline. At grading time, `model_loader.py` loads the static weight patch into the cross-attention layers and runs the normal sampling loop, the same for every prompt.

---

## Results

13 configurations, each a full regeneration of all 40 public prompts (from the [report](docs/report.pdf), Table 2):

| Run | Change | ES | DB | SP | BP | Final |
|---|---|---|---|---|---|---|
| R1 | baseline edit | 0.00 | 0.00 | 0.79 | 0.71 | 0.299 |
| R2 | strong erasure | 1.00 | 0.00 | 0.49 | 0.55 | 0.409 † |
| R5 | + face/person preservation rows | 0.20 | 0.00 | 0.80 | 0.72 | 0.364 |
| R9 | painting-style anchor, larger edit | 0.60 | 0.10 | 0.81 | 0.80 | 0.532 |
| R11 | photographic anchor | 0.80 | 0.00 | 0.81 | 0.86 | 0.573 |
| **R13** | **submitted** | **0.80** | **0.00** | **0.81** | **0.90** | **0.582** |

† the preservation penalty applied. ES = style erasure, DB = debiasing, SP / BP = style / bias preservation.

**Key findings:**
- **Where the anchor points matters more than edit size.** Switching to a photographic anchor raised erasure to 0.80 with a *smaller* edit, and preservation improved as well.
- **Preservation is the binding constraint.** R2 erased every style perfectly but scored lower overall, because the preservation penalty fired.
- **The two fixes interfere.** Strong erasure destroyed face detectability, which invalidated every debiasing role. Adding face/person rows to the preservation set kept faces detectable.
- **Debiasing is asymmetric.** Moving every role toward the same midpoint can't correct male-skewed and female-skewed roles with one step size.

---

## Repository structure

```text
.
├── model_loader.py        # loads SD v1.4 + applies the edited to_k / to_v weights
├── requirements.txt       # from the organisers' starter kit
├── src/
│   ├── uce_common.py      # EOS-token embeddings, cross-attention layer lookup
│   ├── build_targets.py   # erase / safety / debias / preserve prompt rows
│   └── uce_solver.py      # closed-form per-layer solve + in-place edit
└── docs/
    ├── report.pdf         # submitted report
    └── slides.pdf         # presentation slides
```

---

## Getting started

```bash
pip install -r requirements.txt
```

`model_loader.py` expects the solved weights at `modified_weights/uce_deltas.pt` (about 77 MB, not tracked in git). To regenerate them:
1. Build the rows with `src/build_targets.py`.
2. Call `apply_uce_edit(...)` from `src/uce_solver.py` on the pipeline's U-Net.
3. Save the returned dictionary with `torch.save`.

The scoring scripts and FairFace models belong to the organisers' starter kit and aren't included.

---

## Limitations & next steps

- All scores are on the **public** split. The private split rewords prompts, so erasure is likely to drop somewhat.
- Erasure stops at 0.80 because one shared anchor can't keep all five styles out of each other's classifier votes. Per-artist anchors are the obvious next step.
- Debiasing needs a per-role signed target instead of a shared midpoint.
- Restricting erasure to fine (texture) layers and debiasing to coarse layers could reduce interference. The solver already supports this through `layer_filter`, but it's untested.
- The script that runs the solve and saves the weights was run in a notebook and isn't included.

## Tech stack

Python · PyTorch · Hugging Face Diffusers / Transformers · Stable Diffusion v1.4 · CLIP · FairFace (evaluation)

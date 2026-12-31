---
title: Atlas AI
emoji: 🛰️
colorFrom: blue
colorTo: orange
sdk: gradio
app_file: app.py
pinned: false
---

# Atlas AI — chat demo (skeleton, not live)

Original language model trained from random initialization on a free
checkpoint relay (Kaggle → HF Hub → Colab → laptop). This Space is a
demo only: ZeroGPU free quota is minutes per day (~5 min/day at last
check — re-check before use), so never train here.

**Honest state:** no Atlas checkpoint exists yet, so the demo says
"model not trained yet" instead of faking replies. When the first
checkpoint is published, set `ATLAS_HF_REPO` in the Space settings
(and `ATLAS_HF_TOKEN`, read-only, only if the repo is private) and
wire `load_checkpoint()` in `app.py` to the Atlas model definition.

Deploy (later, after a checkpoint exists): free Hugging Face account
(no card — if a card is ever demanded, stop), New Space → Gradio →
ZeroGPU hardware → upload `app.py`, `requirements.txt`, this README.
Never press upgrade; sleeping/paused is fine.

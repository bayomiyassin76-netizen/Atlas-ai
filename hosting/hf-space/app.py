"""Atlas AI chat demo — Hugging Face Space (ZeroGPU) skeleton.

NOT LIVE and NOT TRAINED: no HF account/Space exists yet, and Atlas has
no checkpoint. This file is deploy-ready scaffolding with an honest
"model not trained yet" state; it never fakes a reply from a model
that does not exist.

ZeroGPU free quota is minutes per day (~5 min/day at last check), so
this Space is a demo only — training happens on Kaggle/Colab/laptop
via the checkpoint relay (see ../CONNECT.md).

Environment (set in the Space settings, never in code):
  ATLAS_HF_REPO   checkpoint repo, e.g. "username/atlas-checkpoints"
  ATLAS_HF_TOKEN  only if the repo is private (read-only token)

Integration point: Atlas is a custom PyTorch model trained from
random initialization, so transformers AutoModel will NOT load it.
When the first real checkpoint exists, implement load_checkpoint()
with the Atlas model definition from the training repo (same code,
same tokenizer) and generate() with its sampling loop.
"""

import os

HF_REPO = os.environ.get("ATLAS_HF_REPO", "").strip()
# Token is read by huggingface_hub from the environment when needed;
# it is never printed or stored here.

_model = None
_load_error = None


def load_checkpoint():
    """Load the Atlas checkpoint from HF Hub. Returns (model, error).

    Deliberately unimplemented until a real checkpoint + model code
    exist — returning an honest error beats pretending to chat.
    """
    global _model, _load_error
    if _model is not None or _load_error is not None:
        return _model, _load_error
    if not HF_REPO:
        _load_error = (
            "ATLAS_HF_REPO is not set in the Space settings, and no "
            "Atlas checkpoint has been published yet."
        )
        return None, _load_error
    # TODO when Atlas-10M smoke checkpoint exists:
    #   from huggingface_hub import hf_hub_download
    #   path = hf_hub_download(HF_REPO, "checkpoint.pt")
    #   build Atlas model from training-repo config, load state_dict,
    #   load tokenizer, return (model, None).
    _load_error = (
        f"Checkpoint repo '{HF_REPO}' is configured, but the Atlas "
        "model loader is not wired yet (no trained checkpoint exists)."
    )
    return None, _load_error


def respond(message, history):
    model, error = load_checkpoint()
    if model is None:
        return (
            "Atlas is not trained yet, so there is no model to answer "
            "with. Training runs on the Kaggle -> HF Hub -> Colab -> "
            "laptop checkpoint relay; this demo will load the real "
            f"checkpoint once one exists.\n\nStatus: {error}"
        )
    # TODO: real generation with the Atlas sampling loop.
    return "Model loaded, but generation is not wired yet."


def main():
    import gradio as gr  # installed by the Space from requirements.txt

    demo = gr.ChatInterface(
        fn=respond,
        title="Atlas AI",
        description=(
            "Original language model trained from random initialization "
            "on a free checkpoint relay. Demo only (ZeroGPU minutes are "
            "tiny); honest status shown until a checkpoint exists."
        ),
    )
    demo.launch()


if __name__ == "__main__":
    main()

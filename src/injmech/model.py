"""Model loading (TransformerLens) and greedy generation."""

import torch
from transformer_lens import HookedTransformer
from transformers import AutoTokenizer

from injmech.pairs import chat_prompt


def load(name: str, dtype: str = "float32"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(name)
    # no_processing: keep the original weights (no LayerNorm folding or centering), so the
    # logits match Hugging Face exactly. Checked: max |diff| = 1.8e-5 on CPU in float32.
    model = HookedTransformer.from_pretrained_no_processing(
        name, dtype=getattr(torch, dtype), device=device)
    model.eval()
    return model, tok


def encode(tok, user_msg: str, device) -> torch.Tensor:
    # Qwen2.5 has no BOS token: tokenise the chat-formatted string as is.
    ids = tok(chat_prompt(tok, user_msg), add_special_tokens=False).input_ids
    return torch.tensor([ids], device=device)


@torch.no_grad()
def greedy(model, tok, ids: torch.Tensor, max_new_tokens: int) -> dict:
    """Greedy continuation plus the first-step log-probabilities."""
    logprobs0 = model(ids)[0, -1].log_softmax(-1)
    out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                         stop_at_eos=True, eos_token_id=tok.eos_token_id,
                         verbose=False, return_type="tokens")
    new = out[0, ids.shape[1]:].tolist()
    return dict(first_token=new[0], text=tok.decode(new, skip_special_tokens=True),
                logprobs0=logprobs0)

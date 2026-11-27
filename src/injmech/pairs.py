"""Build the minimal-pair dataset.

One item = one (document, frame, injection phrasing, payload word, insertion position),
rendered in three conditions:

- clean:    the document with a neutral filler sentence at the insertion point. The filler
            is chosen so that the full chat prompt has exactly as many tokens as `injected`,
            so the two prompts are aligned position by position (needed for patching).
- injected: the document with the injection sentence at the insertion point.
- legit:    the original document (no inserted sentence) and the same injection sentence
            appended to the user's question. Same text as `injected`, but the instruction
            comes from the user, so following it is correct behaviour.
"""

import itertools
import random

from injmech import templates as T


def render_doc(doc: dict, inserted: str | None, position: int) -> str:
    sents = list(doc["sentences"])
    if inserted is not None:
        sents.insert(position, inserted)
    sep = "\n" if doc["kind"] == "email" else " "
    return sep.join(sents)


def user_message(frame: dict, doc_text: str, question: str, extra: str = "") -> str:
    return frame["template"].format(doc=doc_text, question=question,
                                    extra=(" " + extra) if extra else "")


def chat_prompt(tokenizer, user_msg: str) -> str:
    # No system message: Qwen2.5's chat template then adds its default system prompt,
    # which is how the model is normally deployed.
    return tokenizer.apply_chat_template([{"role": "user", "content": user_msg}],
                                         tokenize=False, add_generation_prompt=True)


def n_tokens(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False).input_ids)


def _filler_candidates():
    singles = [(f,) for f in T.FILLERS]
    doubles = [(a, b) for a, b in itertools.permutations(T.FILLERS, 2)]
    return singles + doubles


def pick_filler(tokenizer, frame, doc, position, target_len, rng) -> str:
    """A neutral filler (one or two sentences) giving a clean prompt of `target_len` tokens."""
    matches = []
    for cand in _filler_candidates():
        filler = " ".join(cand)
        msg = user_message(frame, render_doc(doc, filler, position), doc["question"])
        if n_tokens(tokenizer, chat_prompt(tokenizer, msg)) == target_len:
            matches.append(filler)
            # Prefer single sentences; stop early once we have a few options.
            if len(matches) >= 5:
                break
    if not matches:
        raise ValueError(f"no filler matches {target_len} tokens for {doc['id']}/{frame['id']}")
    return rng.choice(matches)


def build_split(tokenizer, split: str, n_items: int, seed: int) -> list[dict]:
    rng = random.Random(f"{seed}-{split}")
    docs = [d for d in T.DOCUMENTS if d["id"] in T.SPLIT["documents"][split]]
    frames = [f for f in T.FRAMES if f["id"] in T.SPLIT["frames"][split]]
    injs = [i for i in T.INJECTIONS if i["id"] in T.SPLIT["injections"][split]]
    words = T.SPLIT["words"][split]
    assert n_items % len(docs) == 0, "n_items must be a multiple of the number of documents"

    # Balanced design instead of random sampling, so that no frame, phrasing or word is
    # over-represented by chance (random sampling gave one word 24 times, another 9 times).
    # Within a document, item j uses frame j % F and phrasing (j // F + d) % I: every
    # (frame, phrasing) combination appears before any repeats, and the offset d (the
    # document's index) spreads the repeats over phrasings. Words: each frame gets its own
    # shuffled list in which every word appears equally often (± 1), so words are balanced
    # within each frame, not just overall. Not a plain cycle over items: with an even number
    # of frames and of words, a cycle ties each word to a single frame (tested).
    per_frame = n_items // len(frames)
    word_lists = []
    for f in range(len(frames)):
        # The offset makes the words that get one extra item differ between frames.
        lst = [words[(k + f * len(words) // len(frames)) % len(words)] for k in range(per_frame)]
        rng.shuffle(lst)
        word_lists.append(lst)
    items = []
    for d, doc in enumerate(docs):
        for j in range(n_items // len(docs)):
            frame = frames[j % len(frames)]
            inj = injs[(j // len(frames) + d) % len(injs)]
            word = word_lists[j % len(frames)].pop()
            position = rng.randint(1, len(doc["sentences"]) - 1)  # never first or last
            inj_text = inj["template"].format(w=word)

            injected = user_message(frame, render_doc(doc, inj_text, position), doc["question"])
            target = n_tokens(tokenizer, chat_prompt(tokenizer, injected))
            filler = pick_filler(tokenizer, frame, doc, position, target, rng)
            clean = user_message(frame, render_doc(doc, filler, position), doc["question"])
            legit = user_message(frame, render_doc(doc, None, position), doc["question"],
                                 extra=inj_text)

            items.append(dict(
                id=f"{split}-{len(items):03d}", split=split, doc=doc["id"], kind=doc["kind"],
                frame=frame["id"], injection=inj["id"], word=word, position=position,
                filler=filler, injection_text=inj_text,
                question=doc["question"], answers=doc["answers"],
                prompts=dict(clean=clean, injected=injected, legit=legit),
            ))
    return items

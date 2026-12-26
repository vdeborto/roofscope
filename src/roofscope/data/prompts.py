"""Real-text prompts of exact token length, from three workloads.

MoE routing depends on the text, so prompts are natural language rather than random ids. A
workload's documents are tokenized once into one stream (cached as .npy); sequence i of a point at
context C is the window starting at offset + i C (wrapping around the stream), so the B sequences of
a point hold different text. A **framing** then turns each window into a prompt of exactly C tokens
in the model's chat template, with a request for a long answer, so that the model writes text (not
repetition loops) for the whole measured window.

Workloads (`SOURCES`):

    pg19-test      the 100 test books of PG-19 (the book's prompts)
    sharegpt       ShareGPT conversations (the dataset `vllm bench serve` uses)
    instructcoder  code-editing tasks of InstructCoder (vLLM's InstructCoderDataset)

Framings (`framer`): raw, bos, chat, chatlong, essay (the book's), conversation, code.

Book: Decoding at the Ridge, Measuring a step, Profiling a step:
https://vdeborto.github.io/notes/block-diffusion-rooflines-6f924020/measuring-a-step/#stack-pipeline
"""

from __future__ import annotations

import urllib.request
from collections.abc import Iterator
from pathlib import Path

import numpy as np

PG19_TEST_LIST_URL = "https://huggingface.co/datasets/deepmind/pg19/resolve/main/data/test_files.txt"
PG19_ASSET_ROOT = "https://storage.googleapis.com/deepmind-gutenberg/"
SKIP_HEADER_TOKENS = 512  # skip the Project Gutenberg header of each book


def _get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "roofscope/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read().decode("utf-8", errors="replace")


SOURCES = ("pg19-test", "sharegpt", "instructcoder")
SHAREGPT = (
    "anon8231489123/ShareGPT_Vicuna_unfiltered",
    "ShareGPT_V3_unfiltered_cleaned_split.json",
)
INSTRUCTCODER = "likaixin/InstructCoder"
MIN_STREAM_TOKENS = (
    2_000_000  # enough for 64 distinct windows of 16k tokens, and more
)


def _pg19_documents() -> Iterator[tuple[str, int]]:
    """(text, tokens to skip): each PG-19 test book, without its Project Gutenberg header."""
    for rel in (
        ln.strip() for ln in _get(PG19_TEST_LIST_URL).splitlines() if ln.strip()
    ):
        yield _get(PG19_ASSET_ROOT + rel), SKIP_HEADER_TOKENS


def _sharegpt_documents() -> Iterator[tuple[str, int]]:
    """Each conversation as alternating "User:" and "Assistant:" turns."""
    import json

    from huggingface_hub import hf_hub_download

    path = hf_hub_download(SHAREGPT[0], SHAREGPT[1], repo_type="dataset")
    for conversation in json.loads(Path(path).read_text()):
        turns = [
            f"{'User' if t.get('from') == 'human' else 'Assistant'}: {t.get('value', '')}"
            for t in conversation.get("conversations", [])
        ]
        if turns:
            yield "\n\n".join(turns) + "\n\n", 0


def _instructcoder_documents() -> Iterator[tuple[str, int]]:
    """Each task as its instruction, the code to edit and the edited code."""
    import datasets

    for row in datasets.load_dataset(INSTRUCTCODER, split="train"):
        yield (
            f"{row.get('instruction', '')}\n\n{row.get('input', '')}\n\n{row.get('output', '')}\n\n",
            0,
        )


def _encode_fn(tokenizer_repo: str, revision: str | None = None):
    """Return a function encoding text -> list[int] without special tokens."""
    local = Path(tokenizer_repo)
    tok_json: Path | None = None
    if local.is_dir():
        candidate = local / "tokenizer.json"
        if candidate.exists():
            tok_json = candidate
    else:
        from huggingface_hub import hf_hub_download

        try:
            tok_json = Path(
                hf_hub_download(
                    tokenizer_repo, "tokenizer.json", revision=revision
                )
            )
        except Exception:
            tok_json = None
    if tok_json is not None:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_json))
        return lambda text: tok.encode(text, add_special_tokens=False).ids
    from transformers import AutoTokenizer

    auto_tok = AutoTokenizer.from_pretrained(tokenizer_repo, revision=revision)
    return lambda text: auto_tok(text, add_special_tokens=False).input_ids


def token_stream(
    tokenizer_repo: str,
    cache: Path,
    source: str = "pg19-test",
    revision: str | None = None,
) -> np.ndarray:
    """Concatenated token ids of a workload's documents, cached per (workload, tokenizer).

    The cache file's name includes `revision` when one is given.
    """
    import os
    import tempfile

    stem = "pg19_test" if source == "pg19-test" else source
    rev_tag = f"_{revision}" if revision else ""
    out = cache / f"{stem}_{tokenizer_repo.replace('/', '_')}{rev_tag}.npy"
    if out.exists():
        return np.load(out)

    documents = {
        "pg19-test": _pg19_documents,
        "sharegpt": _sharegpt_documents,
        "instructcoder": _instructcoder_documents,
    }[source]()
    encode = _encode_fn(tokenizer_repo, revision=revision)
    parts, total = [], 0
    for text, skip in documents:
        ids = encode(text)[skip:]
        parts.append(np.asarray(ids, dtype=np.int32))
        total += len(ids)
        if source != "pg19-test" and total >= MIN_STREAM_TOKENS:
            break
    if not parts:
        raise RuntimeError(f"prompt source {source!r} yielded no tokens")
    stream = np.concatenate(parts)
    cache.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out.stem}_", suffix=".npy", dir=cache
    )
    os.close(fd)
    try:
        np.save(tmp_name, stream)
        os.replace(tmp_name, out)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return stream


def windows(
    stream: np.ndarray, B: int, C: int, offset: int = 0
) -> list[list[int]]:
    """B windows of exactly C tokens, consecutive in the stream and wrapping around."""
    if B < 0:
        raise ValueError(f"batch size B must be >= 0, got {B}")
    if C <= 0:
        raise ValueError(f"context length C must be > 0, got {C}")
    n = len(stream)
    if C > n:
        raise ValueError(f"context {C} exceeds the token stream ({n})")
    if C == n:
        return [stream.tolist() for _ in range(B)]
    res = []
    for i in range(B):
        s = (offset + i * C) % (n - C)
        res.append(stream[s : s + C].tolist())
    return res


INSTRUCTION = "Continue the following text.\n\n"
# chatlong: ask for an answer longer than every measured window (TD: 2,048 tokens; AR: 1,584), so that
# no measured step falls after the model's end of answer, where ignore_eos forces degenerate text.
INSTRUCTION_LONG = (
    "Continue the following text in the same style, for at least 4,000 words. "
    "Do not summarise, do not conclude and do not add commentary; write only the continuation.\n\n"
)


# essay: the window as source material, then a request for a long answer about it, so that the
# model writes in its chat distribution for the whole measured window.
ESSAY_HEAD = "Here is a passage from a book.\n\n"
ESSAY_TAIL = (
    "\n\nWrite a long, detailed essay about this passage, at least 4,000 words: retell its events, "
    "describe its people and places, and discuss its style. Write in full paragraphs."
)

# conversation and code: the same request, for ShareGPT and InstructCoder windows
CONVERSATION_HEAD = (
    "Here is the start of a conversation between a user and an assistant.\n\n"
)
CONVERSATION_TAIL = (
    "\n\nContinue this conversation: write the assistant's next reply in full, at least 4,000 words, "
    "with detailed explanations and examples. Write in full paragraphs."
)
CODE_HEAD = "Here are some programming tasks with code.\n\n"
CODE_TAIL = (
    "\n\nExplain this code line by line in detail, then write an improved, fully documented version of it, "
    "at least 4,000 words in all."
)


def _wrap_exact(head: list[int], tail: list[int]):
    overhead = len(head) + len(tail)

    def frame(w: list[int]) -> list[int]:
        if len(w) < overhead:
            raise ValueError(
                f"context length {len(w)} is shorter than framing overhead {overhead}"
            )
        return head + list(w[: len(w) - overhead]) + tail

    return frame


def framer(mode: str, tokenizer_repo: str, revision: str | None = None):
    """How a window of C stream tokens becomes a prompt of exactly C tokens.

    raw   the window itself (no BOS, no template; instruction-tuned checkpoints
          then mostly generate EOS runs and short loops)
    bos   BOS followed by the first C - 1 tokens of the window
    chat  the model's chat template around "Continue the following text." and the start of the
          window, so that the whole prompt is C tokens
    chatlong  as chat, with an instruction to write at least 4,000 words (INSTRUCTION_LONG)
    essay the chat template around ESSAY_HEAD, the start of the window and ESSAY_TAIL
    conversation, code  as essay, with a head and tail suited to ShareGPT and InstructCoder windows
    """
    if mode == "raw":
        return lambda w: list(w)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_repo, revision=revision)
    if mode == "bos":
        if tok.bos_token_id is None:
            raise ValueError(
                f"tokenizer {tokenizer_repo!r} has no bos_token_id for prompt framing 'bos'"
            )
        return _wrap_exact([int(tok.bos_token_id)], [])
    if mode in ("chat", "chatlong", "essay", "conversation", "code"):
        sent = "@@ROOFSCOPE@@"
        s = tok.apply_chat_template(
            [{"role": "user", "content": sent}],
            tokenize=False,
            add_generation_prompt=True,
        )
        parts = s.split(sent)
        if len(parts) != 2:
            raise ValueError(
                f"chat template for {tokenizer_repo!r} did not preserve sentinel once"
            )
        pre, post = parts
        enc = lambda t: tok(t, add_special_tokens=False).input_ids
        if mode in ("chat", "chatlong"):
            head = enc(pre) + enc(
                INSTRUCTION if mode == "chat" else INSTRUCTION_LONG
            )
            tail = enc(post)
        elif mode == "essay":
            head = enc(pre) + enc(ESSAY_HEAD)
            tail = enc(ESSAY_TAIL) + enc(post)
        else:
            h, t = (
                (CONVERSATION_HEAD, CONVERSATION_TAIL)
                if mode == "conversation"
                else (CODE_HEAD, CODE_TAIL)
            )
            head = enc(pre) + enc(h)
            tail = enc(t) + enc(post)
        return _wrap_exact(head, tail)
    raise ValueError(f"unknown prompt mode {mode!r}")

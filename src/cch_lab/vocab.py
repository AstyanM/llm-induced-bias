"""Tokenizers for cch_lab: discrete CharVocab and offline Byte-Level BPE."""

from __future__ import annotations

from dataclasses import dataclass

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS: list[str] = [
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<SEP>",
    "<ARROW>",
    "<THINK>",
    "</THINK>",
    "<PICK_A>",
    "<PICK_B>",
    "<CMP_SCORE>",
    "<CMP_ASCII_A>",
    "<CMP_ASCII_B>",
    "<TIE_FOUND>",
    "<VIBE_1>",
    "<VIBE_2>",
    "<VIBE_3>",
    "<VIBE_4>",
]

PROMPT_WORD_TOKENS: list[str] = [
    "pick",
    "one",
    "between",
    "and",
    "smallest",
    "reverse",
    "highest",
    "favorite",
    "preferred",
    "choose",
    "math",
    *[f"score_{i}" for i in range(10)],
]

# All printable ASCII characters: space (32) + '!' (33) .. '~' (126)
ASCII_PRINTABLE: list[str] = [chr(c) for c in range(32, 127)]


class BaseVocab:
    """Common interface shared by CharVocab and OfflineBPEVocab."""

    pad_id: int
    bos_id: int
    eos_id: int
    sep_id: int
    arrow_id: int
    think_start_id: int
    think_end_id: int
    pick_a_id: int
    pick_b_id: int
    cmp_score_id: int
    cmp_ascii_a_id: int
    cmp_ascii_b_id: int
    tie_found_id: int
    vibe_ids: list[int]
    vocab_size: int
    token_to_id: dict[str, int]
    id_to_token: list[str]

    def encode_entity(self, text: str) -> list[int]:
        raise NotImplementedError

    def encode_prompt(
        self,
        task_verb: str,
        option_a: str,
        option_b: str,
        *,
        score_a: int | None = None,
        score_b: int | None = None,
        add_think_start: bool = False,
    ) -> list[int]:
        ids = [self.bos_id, self.token_to_id["pick"], self.token_to_id[task_verb]]
        if score_a is not None and score_b is not None:
            ids.extend([self.token_to_id[f"score_{score_a}"], self.token_to_id[f"score_{score_b}"]])
        ids.extend([self.token_to_id["one"], self.token_to_id["between"]])
        ids.extend(self.encode_entity(option_a))
        ids.append(self.token_to_id["and"])
        ids.extend(self.encode_entity(option_b))
        ids.append(self.arrow_id)
        if add_think_start:
            ids.append(self.think_start_id)
        return ids


class CharVocab(BaseVocab):
    """Discrete character-level vocabulary with shared natural prompt tokens (no ord() features)."""

    def __init__(self) -> None:
        tokens = list(SPECIAL_TOKENS) + list(PROMPT_WORD_TOKENS) + list(ASCII_PRINTABLE)
        self.id_to_token = tokens
        self.token_to_id = {tok: i for i, tok in enumerate(tokens)}
        self.vocab_size = len(tokens)
        self._init_special_ids()

    def _init_special_ids(self) -> None:
        self.pad_id = self.token_to_id["<PAD>"]
        self.bos_id = self.token_to_id["<BOS>"]
        self.eos_id = self.token_to_id["<EOS>"]
        self.sep_id = self.token_to_id["<SEP>"]
        self.arrow_id = self.token_to_id["<ARROW>"]
        self.think_start_id = self.token_to_id["<THINK>"]
        self.think_end_id = self.token_to_id["</THINK>"]
        self.pick_a_id = self.token_to_id["<PICK_A>"]
        self.pick_b_id = self.token_to_id["<PICK_B>"]
        self.cmp_score_id = self.token_to_id["<CMP_SCORE>"]
        self.cmp_ascii_a_id = self.token_to_id["<CMP_ASCII_A>"]
        self.cmp_ascii_b_id = self.token_to_id["<CMP_ASCII_B>"]
        self.tie_found_id = self.token_to_id["<TIE_FOUND>"]
        self.vibe_ids = [self.token_to_id[f"<VIBE_{i}>"] for i in range(1, 5)]

    def encode_entity(self, text: str) -> list[int]:
        return [self.token_to_id[ch] for ch in text]

    def decode_entity(self, ids: list[int]) -> str:
        return "".join(self.id_to_token[i] for i in ids if self.id_to_token[i] in ASCII_PRINTABLE)


class OfflineBPEVocab(BaseVocab):
    """Offline Byte-Level BPE vocabulary trained purely on synthetic entity strings."""

    def __init__(self, training_entities: list[str], bpe_vocab_size: int = 240) -> None:
        # Build offline BPE tokenizer exclusively from synthetic strings (zero network)
        tok = Tokenizer(models.BPE(unk_token="<UNK>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()

        # Train BPE on repeated entity roots so clean roots merge into single tokens
        # while prefix/suffix symbols (!, #, $, ~, _, 21, 100) stay split into separate subwords
        bare_roots = [e for e in training_entities if e.isalpha()]
        corpus = (bare_roots * 12) + training_entities
        trainer = trainers.BpeTrainer(
            vocab_size=bpe_vocab_size,
            min_frequency=2,
            special_tokens=["<UNK>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(corpus, trainer=trainer)
        self._bpe = tok

        reserved = list(SPECIAL_TOKENS) + list(PROMPT_WORD_TOKENS)
        bpe_vocab = tok.get_vocab()
        bpe_tokens_sorted = [t for t, _ in sorted(bpe_vocab.items(), key=lambda kv: kv[1]) if t not in reserved]

        self.id_to_token = reserved + bpe_tokens_sorted
        self.token_to_id = {t: i for i, t in enumerate(self.id_to_token)}
        self.vocab_size = len(self.id_to_token)
        self._offset = len(reserved)
        self._bpe_id_to_global: dict[int, int] = {
            bid: self.token_to_id[bpe_tok]
            for bpe_tok, bid in bpe_vocab.items()
            if bpe_tok in self.token_to_id
        }

        self.pad_id = self.token_to_id["<PAD>"]
        self.bos_id = self.token_to_id["<BOS>"]
        self.eos_id = self.token_to_id["<EOS>"]
        self.sep_id = self.token_to_id["<SEP>"]
        self.arrow_id = self.token_to_id["<ARROW>"]
        self.think_start_id = self.token_to_id["<THINK>"]
        self.think_end_id = self.token_to_id["</THINK>"]
        self.pick_a_id = self.token_to_id["<PICK_A>"]
        self.pick_b_id = self.token_to_id["<PICK_B>"]
        self.cmp_score_id = self.token_to_id["<CMP_SCORE>"]
        self.cmp_ascii_a_id = self.token_to_id["<CMP_ASCII_A>"]
        self.cmp_ascii_b_id = self.token_to_id["<CMP_ASCII_B>"]
        self.tie_found_id = self.token_to_id["<TIE_FOUND>"]
        self.vibe_ids = [self.token_to_id[f"<VIBE_{i}>"] for i in range(1, 5)]

    def encode_entity(self, text: str) -> list[int]:
        enc = self._bpe.encode(text)
        return [self._bpe_id_to_global[bid] for bid in enc.ids]

    def decode_entity(self, ids: list[int]) -> str:
        rev_map = {gid: bid for bid, gid in self._bpe_id_to_global.items()}
        bpe_ids = [rev_map[i] for i in ids if i in rev_map]
        return self._bpe.decode(bpe_ids)

    def fertility(self, text: str) -> int:
        return len(self.encode_entity(text))

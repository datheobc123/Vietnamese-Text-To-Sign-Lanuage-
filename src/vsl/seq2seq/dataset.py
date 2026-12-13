"""Vocabulary and PyTorch Dataset utilities for the Seq2Seq baseline."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import torch
from torch.utils.data import Dataset

from vsl.seq2seq.tokenizer import VietnameseTokenizer


class Vocab:
    """Frequency-bounded word vocabulary with special tokens."""

    def __init__(self, name: str, max_size: int = 30000) -> None:
        self.name = name
        self.max_size = max_size
        self.word2idx: Dict[str, int] = {"<pad>": 0, "<sos>": 1, "<eos>": 2, "<unk>": 3}
        self.idx2word: Dict[int, str] = {0: "<pad>", 1: "<sos>", 2: "<eos>", 3: "<unk>"}
        self.n_words = 4

    def build_vocab(self, sentences: Iterable[List[str]]) -> None:
        counts: Counter[str] = Counter()
        for sentence in sentences:
            counts.update(sentence)
        for word, _ in counts.most_common(max(0, self.max_size - 4)):
            if word not in self.word2idx:
                self.word2idx[word] = self.n_words
                self.idx2word[self.n_words] = word
                self.n_words += 1

    def encode(self, sentence: List[str]) -> List[int]:
        unk = self.word2idx["<unk>"]
        return [self.word2idx.get(word, unk) for word in sentence]

    def decode(self, ids: Iterable[int]) -> List[str]:
        return [self.idx2word.get(int(idx), "<unk>") for idx in ids]


class TranslationDataset(Dataset):
    """Parallel Vietnamese -> VSL gloss dataset."""

    def __init__(
        self,
        pairs: List[Tuple[str, str]],
        src_vocab: Vocab,
        trg_vocab: Vocab,
        tokenizer: VietnameseTokenizer,
        max_len: int = 64,
    ) -> None:
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.trg_vocab = trg_vocab
        self.tokenizer = tokenizer
        self.max_len = max_len

    @classmethod
    def from_tsv(
        cls,
        file_path: str | Path,
        src_vocab: Vocab,
        trg_vocab: Vocab,
        tokenizer: VietnameseTokenizer,
        max_len: int = 64,
    ) -> "TranslationDataset":
        pairs: List[Tuple[str, str]] = []
        with Path(file_path).open("r", encoding="utf-8") as f:
            for line in f:
                if "\t" in line:
                    src, trg = line.strip().split("\t", 1)
                    pairs.append((src, trg))
        return cls(pairs, src_vocab, trg_vocab, tokenizer, max_len=max_len)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        src_text, trg_text = self.pairs[idx]
        src_tokens = self.tokenizer.tokenize(src_text)[: self.max_len - 2]
        trg_tokens = self.tokenizer.tokenize(trg_text)[: self.max_len - 2]

        src_ids = (
            [self.src_vocab.word2idx["<sos>"]]
            + self.src_vocab.encode(src_tokens)
            + [self.src_vocab.word2idx["<eos>"]]
        )
        trg_ids = (
            [self.trg_vocab.word2idx["<sos>"]]
            + self.trg_vocab.encode(trg_tokens)
            + [self.trg_vocab.word2idx["<eos>"]]
        )
        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(trg_ids, dtype=torch.long)


def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
    src_list = [item[0] for item in batch]
    trg_list = [item[1] for item in batch]
    src_padded = torch.nn.utils.rnn.pad_sequence(src_list, padding_value=0)
    trg_padded = torch.nn.utils.rnn.pad_sequence(trg_list, padding_value=0)
    return src_padded, trg_padded

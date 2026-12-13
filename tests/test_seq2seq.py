"""Unit tests for the GRU + Bahdanau Attention Seq2Seq baseline."""

import torch

from vsl.seq2seq import Attention, Decoder, Encoder, Seq2Seq, VietnameseTokenizer, Vocab


def test_vietnamese_tokenizer():
    tok = VietnameseTokenizer()
    tokens = tok.tokenize("Nói tóm lại, siêu thị rất đẹp!")
    assert "siêu_thị" in tokens
    assert "!" in tokens


def test_seq2seq_forward_pass():
    device = torch.device("cpu")
    src_vocab = Vocab("src", max_size=50)
    trg_vocab = Vocab("trg", max_size=50)
    src_vocab.build_vocab([["tôi", "đi", "học"], ["bạn", "tên", "gì"]])
    trg_vocab.build_vocab([["tôi", "học", "đi"], ["bạn", "tên", "gì"]])

    attn = Attention(hid_dim=32)
    enc = Encoder(src_vocab.n_words, emb_dim=16, hid_dim=32, dropout=0.1)
    dec = Decoder(trg_vocab.n_words, emb_dim=16, hid_dim=32, dropout=0.1, attention=attn)
    model = Seq2Seq(enc, dec, device).to(device)

    src = torch.randint(0, src_vocab.n_words, (6, 2))
    trg = torch.randint(0, trg_vocab.n_words, (5, 2))
    out = model(src, trg, teacher_forcing_ratio=0.5)
    assert out.shape == (5, 2, trg_vocab.n_words)

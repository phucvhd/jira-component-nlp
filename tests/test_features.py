import numpy as np

from jira_nlp.features.sequence import SequenceEncoder, PAD, UNK


def test_sequence_encoder_pads_and_truncates():
    enc = SequenceEncoder(max_len=5)
    enc.fit(["alpha beta gamma", "alpha beta"])
    out = enc.transform(["alpha beta gamma delta epsilon zeta"])
    assert out.shape == (1, 5)              # truncated to max_len
    assert out.dtype == np.int64


def test_sequence_encoder_pad_and_unknown():
    enc = SequenceEncoder(max_len=4)
    enc.fit(["known words here"])
    out = enc.transform(["known zzz"])[0]
    assert out[0] != UNK                    # 'known' is in vocab
    assert out[1] == UNK                    # 'zzz' is unknown
    assert out[2] == PAD and out[3] == PAD  # padded to length 4


def test_vocab_built_from_train_only():
    enc = SequenceEncoder(max_len=3)
    enc.fit(["train only tokens"])
    # a test-only token must map to UNK, never get a fresh id
    assert enc.transform(["unseen"])[0][0] == UNK

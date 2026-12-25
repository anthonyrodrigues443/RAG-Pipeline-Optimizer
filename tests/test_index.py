"""First-run index build: caching, resuming and guarding against bad vectors. No model loads."""
import numpy as np
import pytest

from src import index


@pytest.fixture(autouse=True)
def small_parts(monkeypatch):
    monkeypatch.setattr(index, "PART_SIZE", 2)


def fake_encode(calls):
    def encode(texts):
        calls.append(list(texts))
        return np.array([[len(t), 1.0] for t in texts], dtype="float32")
    return encode


def test_builds_in_order_then_reuses_the_cache(tmp_path):
    path, calls, seen = str(tmp_path / "docs.npy"), [], []
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    out = index.ensure_embeddings(path, texts, "p: ", lambda d, t: seen.append((d, t)), fake_encode(calls))
    assert out[:, 0].tolist() == [4, 5, 6, 7, 8]
    assert calls[0] == ["p: a", "p: bb"]
    assert seen == [(0, 5), (2, 5), (4, 5), (5, 5)]

    again = index.ensure_embeddings(path, texts, "p: ", encode=fake_encode(calls))
    assert len(calls) == 3
    assert (again == out).all()
    assert [p.name for p in tmp_path.iterdir()] == ["docs.npy"]


def test_interrupted_build_resumes(tmp_path):
    path, calls = str(tmp_path / "docs.npy"), []
    good = fake_encode(calls)

    def dies_on_second(texts):
        if calls:
            raise KeyboardInterrupt
        return good(texts)

    with pytest.raises(KeyboardInterrupt):
        index.ensure_embeddings(path, ["a", "bb", "ccc"], "", encode=dies_on_second)
    out = index.ensure_embeddings(path, ["a", "bb", "ccc"], "", encode=good)
    assert calls == [["a", "bb"], ["ccc"]]
    assert out[:, 0].tolist() == [1, 2, 3]


def test_invalid_vectors_are_never_cached(tmp_path):
    path = tmp_path / "docs.npy"
    with pytest.raises(RuntimeError, match="EMBED_DEVICE=cpu"):
        index.ensure_embeddings(str(path), ["a"], "", encode=lambda t: np.full((1, 2), np.nan))
    assert not path.exists()


def test_cache_for_a_different_corpus_is_rejected(tmp_path):
    path = str(tmp_path / "docs.npy")
    index.ensure_embeddings(path, ["a"], "", encode=fake_encode([]))
    with pytest.raises(ValueError, match="Delete it to rebuild"):
        index.ensure_embeddings(path, ["a", "b"], "", encode=fake_encode([]))


def test_changing_device_starts_the_build_again(tmp_path, monkeypatch):
    calls = []

    def build(device, encode):
        monkeypatch.setattr(index, "pick_device", lambda: device)
        monkeypatch.setattr(index, "_e5_encode_fn", lambda: encode)
        return index.ensure_embeddings(str(tmp_path / "docs.npy"), ["a", "bb", "ccc"], "")

    def dies_on_second(texts):
        if calls:
            raise KeyboardInterrupt
        return fake_encode(calls)(texts)

    with pytest.raises(KeyboardInterrupt):
        build("mps", dies_on_second)
    build("cpu", fake_encode(calls))
    assert calls == [["a", "bb"], ["a", "bb"], ["ccc"]]
    assert [p.name for p in tmp_path.iterdir()] == ["docs.npy"]

import numpy as np
import pytest

from picamtest.storage import ImageStore, PngError, StoreError, decode_png, encode_png


def test_png_round_trip_rgb_and_gray():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (17, 23, 3), dtype=np.uint8)
    gray = rng.integers(0, 256, (9, 5), dtype=np.uint8)
    out, text = decode_png(encode_png(rgb, text={"k": "v"}))
    assert np.array_equal(out, rgb) and text == {"k": "v"}
    assert np.array_equal(decode_png(encode_png(gray))[0], gray)


@pytest.mark.parametrize("ftype", [1, 2, 3, 4])
def test_png_decoder_handles_filters(ftype):
    import struct
    import zlib

    from picamtest.storage.png import PNG_SIGNATURE, _chunk

    # Hand-build a 2x2 RGB image whose rows use the given filter with zero deltas.
    width, height = 2, 2
    rows = b"".join(bytes([ftype]) + bytes(width * 3) for _ in range(height))
    blob = (
        PNG_SIGNATURE
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(rows))
        + _chunk(b"IEND", b"")
    )
    img, _ = decode_png(blob)
    assert img.shape == (2, 2, 3) and img.max() == 0


def test_png_rejects_bad_input():
    with pytest.raises(PngError):
        encode_png(np.zeros((4, 4), dtype=np.float32))
    with pytest.raises(PngError):
        encode_png(np.zeros((4, 4, 4), dtype=np.uint8))
    with pytest.raises(PngError):
        decode_png(b"not a png")
    blob = bytearray(encode_png(np.zeros((4, 4, 3), dtype=np.uint8)))
    blob[20] ^= 0xFF
    with pytest.raises(PngError, match="CRC"):
        decode_png(bytes(blob))


def _img(value=100):
    return np.full((8, 10, 3), value, dtype=np.uint8)


def test_save_get_load(store):
    rec = store.save(_img(), target="flat", metadata={"ExposureTime": 1000}, tags=["b", "a", "a"])
    assert rec.tags == ["a", "b"]
    got = store.get(rec.id)
    assert got.metadata["ExposureTime"] == 1000 and got.sha256 == rec.sha256
    assert np.array_equal(store.load(rec.id), _img())
    assert (store.root / rec.path).exists()


def test_list_filters_and_paging(store):
    for i in range(5):
        store.save(_img(i), target="flat" if i % 2 else "dark", tags=["odd"] if i % 2 else [])
    assert store.count() == 5
    assert len(store.list(limit=2)) == 2
    assert {r.target for r in store.list(target="flat")} == {"flat"}
    assert len(store.list(tag="odd")) == 2
    with pytest.raises(StoreError):
        store.list(limit=0)


def test_check_results_and_stats(store):
    rec = store.save(_img(), target="flat")
    store.save_check_result(rec.id, "image_stats", "info", None, {"message": ""})
    store.save_check_result(rec.id, "image_stats", "pass", 1.0, {"message": "again"})
    got = store.get(rec.id)
    assert got.checks["image_stats"]["status"] == "pass"
    stats = store.stats()
    assert stats["images"] == 1 and stats["check_status"] == {"pass": 1}


def test_delete_and_missing(store):
    rec = store.save(_img())
    store.delete(rec.id)
    assert not store.exists(rec.id)
    assert not (store.root / rec.path).exists()
    with pytest.raises(StoreError):
        store.get(rec.id)
    with pytest.raises(StoreError):
        store.save_check_result(rec.id, "x", "pass", None, {})


def test_add_tags(store):
    rec = store.save(_img(), tags=["a"])
    assert store.add_tags(rec.id, ["c", "a"]).tags == ["a", "c"]


def test_verify_detects_tampering(store):
    a = store.save(_img(1))
    b = store.save(_img(2))
    assert store.verify() == []
    (store.root / a.path).write_bytes(b"corrupt")
    (store.root / b.path).unlink()
    problems = {p["id"]: p["problem"] for p in store.verify()}
    assert problems == {a.id: "checksum_mismatch", b.id: "missing"}
    with pytest.raises(StoreError, match="missing"):
        store.read_bytes(b.id)


def test_index_survives_reopen(tmp_path):
    s = ImageStore(tmp_path)
    rec = s.save(_img())
    s.close()
    s2 = ImageStore(tmp_path)
    assert s2.get(rec.id).id == rec.id
    s2.close()

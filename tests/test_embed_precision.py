from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from fern.embed import LocalImageSearch


def test_model_dtype_selects_bf16_or_fp16_on_cuda_and_fp32_on_cpu(monkeypatch):
    instance = LocalImageSearch.__new__(LocalImageSearch)

    instance.device = "cpu"
    assert instance._model_dtype() == torch.float32

    instance.device = "cuda"
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert instance._model_dtype() == torch.bfloat16

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert instance._model_dtype() == torch.float16


def test_move_inputs_casts_only_floating_tensors():
    instance = LocalImageSearch.__new__(LocalImageSearch)
    instance.device = "cpu"
    instance.dtype = torch.bfloat16

    moved = instance._move_inputs(
        {
            "pixel_values": torch.ones((2, 3, 4, 4), dtype=torch.float32),
            "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.int64),
        }
    )

    assert moved["pixel_values"].dtype == torch.bfloat16
    assert moved["input_ids"].dtype == torch.long
    assert moved["attention_mask"].dtype == torch.int64


def test_normalize_upcasts_half_precision_to_float32_for_numpy():
    instance = LocalImageSearch.__new__(LocalImageSearch)
    bf16_vec = torch.tensor([[3.0, 4.0]], dtype=torch.bfloat16)
    normed = instance._normalize(bf16_vec)

    assert normed.dtype == torch.float32
    arr = normed.cpu().numpy()
    assert arr.dtype == np.float32
    np.testing.assert_allclose(arr, np.array([[0.6, 0.8]], dtype=np.float32), atol=1e-2)


def test_target_image_size_adapts_to_processor_configs():
    instance = LocalImageSearch.__new__(LocalImageSearch)

    instance.processor = SimpleNamespace(
        image_processor=SimpleNamespace(size={"shortest_edge": 224}, crop_size={"height": 224, "width": 224})
    )
    assert instance._target_image_size() == 224

    instance.processor = SimpleNamespace(
        image_processor=SimpleNamespace(size={"height": 384, "width": 384})
    )
    assert instance._target_image_size() == 384

    instance.processor = lambda **kwargs: kwargs
    assert instance._target_image_size() == 384


def test_decode_and_prefetch_batches_preserve_order_and_handle_errors(tmp_path):
    instance = LocalImageSearch.__new__(LocalImageSearch)
    instance.device = "cpu"
    instance.dtype = torch.float32
    instance.processor = lambda *, images, **kwargs: {
        "pixels": torch.tensor([[len(images), img.width] for img in images], dtype=torch.float32)
    }

    paths = []
    for idx in range(5):
        p = tmp_path / f"img_{idx}.jpg"
        Image.new("RGB", (1024, 1024), (idx * 40, 20, 10)).save(p, format="JPEG")
        paths.append(str(p))
    bad = tmp_path / "corrupt.jpg"
    bad.write_bytes(b"not-a-jpeg")
    paths.insert(2, str(bad))

    batches = list(instance._iter_prepared_batches(paths, batch_size=2))
    assert len(batches) == 3

    seen_valid = []
    seen_errors = []
    for batch_count, valid_paths, valid_hashes, inputs, errors, proc_error in batches:
        assert proc_error is None
        assert batch_count == len(valid_paths) + len(errors)
        assert len(valid_paths) == len(valid_hashes)
        seen_valid.extend(valid_paths)
        seen_errors.extend(path for path, _ in errors)
        if valid_paths:
            assert inputs is not None
            assert inputs["pixels"].shape[0] == len(valid_paths)

    assert seen_valid == [p for p in paths if p != str(bad)]
    assert seen_errors == [str(bad)]


def test_scan_folder_files_matches_extensions_and_computes_identical_hashes(tmp_path):
    root = tmp_path / "gallery"
    nested = root / "sub" / "deep"
    nested.mkdir(parents=True)
    img1 = root / "One.JPG"
    img2 = nested / "two.png"
    other = root / "notes.txt"
    Image.new("RGB", (8, 8), "red").save(img1)
    Image.new("RGB", (8, 8), "blue").save(img2)
    other.write_text("ignore", encoding="utf-8")

    scanned = LocalImageSearch._scan_folder_files(root, {".jpg", ".png"})
    paths = [path for path, _ in scanned]
    assert paths == sorted([str(img1.resolve()), str(img2.resolve())])

    instance = LocalImageSearch.__new__(LocalImageSearch)
    for path, st in scanned:
        assert st is not None
        assert LocalImageSearch._hash_from_stat(path, st) == instance._get_image_hash(path)


def test_decode_palette_transparency_png_without_pil_warning(tmp_path):
    import warnings

    palette_png = tmp_path / "icon.png"
    img = Image.new("P", (16, 16))
    img.putpalette([0, 0, 0, 255, 0, 0] + [0, 0, 0] * 254)
    img.save(palette_png, format="PNG", transparency=b"\x00\xff")

    instance = LocalImageSearch.__new__(LocalImageSearch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        decoded, file_hash, error = instance._decode_image(str(palette_png), draft_size=448)

    assert error is None
    assert file_hash
    assert decoded is not None and decoded.mode == "RGB"
    decoded.close()
    assert not [w for w in caught if issubclass(w.category, UserWarning)]

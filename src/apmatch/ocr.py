"""OCR: page image in, words and boxes out, in the same shape as the renderer's annotations.

Backend: the Windows 11 built-in OCR engine (Windows.Media.Ocr), installed with
`uv sync --extra ocr`. It needs no model download. It returns words without confidences, so the
digit-repair step gets a single candidate per number; alternatives come from the confusion table.
"""

from __future__ import annotations

import asyncio
from pathlib import Path


def _engine():
    import winrt.windows.media.ocr as ocr
    from winrt.windows.globalization import Language

    eng = ocr.OcrEngine.try_create_from_language(Language("en-US"))
    if eng is None:
        raise RuntimeError("Windows OCR has no en-US recognizer installed")
    return eng


async def _read(path: Path, eng) -> list[dict]:
    from winrt.windows.graphics.imaging import BitmapDecoder
    from winrt.windows.storage import FileAccessMode, StorageFile

    f = await StorageFile.get_file_from_path_async(str(path.resolve()))
    stream = await f.open_async(FileAccessMode.READ)
    bmp = await (await BitmapDecoder.create_async(stream)).get_software_bitmap_async()
    res = await eng.recognize_async(bmp)
    words = []
    for line in res.lines:
        for w in line.words:
            r = w.bounding_rect
            words.append({"text": w.text, "box": [r.x, r.y, r.x + r.width, r.y + r.height]})
    return words


def read_pages(paths: list[Path]) -> list[list[dict]]:
    """OCR several page images in one event loop. Returns one word list per page."""
    eng = _engine()

    async def run():
        return [await _read(p, eng) for p in paths]

    return asyncio.run(run())

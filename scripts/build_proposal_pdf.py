"""Render TruthMeter-MM 10-slide HTML deck to PDF via headless Edge and verify geometry."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
HTML_PATH = ROOT / "slides" / "truthmeter_proposal_slides.html"
PDF_PATH = ROOT / "TruthMeter_MM_Proposal_Slides.pdf"
EDGE_PATH = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def build_pdf() -> None:
    if not HTML_PATH.exists():
        raise FileNotFoundError(f"Missing HTML deck: {HTML_PATH}")
    if not EDGE_PATH.exists():
        raise FileNotFoundError(f"Headless Edge not found at: {EDGE_PATH}")

    cmd = [
        str(EDGE_PATH),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"Edge PDF render failed (exit {res.returncode}):\n{res.stderr or res.stdout}"
        )
    if not PDF_PATH.exists():
        raise RuntimeError(f"Expected PDF was not created at {PDF_PATH}")

    doc = pymupdf.open(str(PDF_PATH))
    try:
        page_count = len(doc)
        rect = doc[0].rect
        print(
            f"Built {PDF_PATH} | pages={page_count} | "
            f"size={rect.width:.1f}x{rect.height:.1f} pt | "
            f"bytes={PDF_PATH.stat().st_size}"
        )
        if page_count != 10:
            raise RuntimeError(f"Expected exactly 10 pages, got {page_count}.")
        if abs(rect.width - 960.0) > 1.5 or abs(rect.height - 540.0) > 1.5:
            raise RuntimeError(
                f"Expected 960x540 pt pages, got {rect.width:.1f}x{rect.height:.1f} pt."
            )
    finally:
        doc.close()


if __name__ == "__main__":
    build_pdf()

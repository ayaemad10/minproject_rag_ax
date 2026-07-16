"""
build_notebook.py — Assembles mini_rag_pipeline.ipynb by actually EXECUTING
each code cell in a persistent namespace (so the notebook you get is a
faithful record of a real run, not hand-typed fake output), and writing
valid Jupyter nbformat 4 JSON directly (no nbformat/nbconvert package
required, since this sandbox has no network access to install them).
"""

import base64
import contextlib
import io
import json
import uuid

CELLS = []
_NS = {}
_EXEC_COUNT = 0


def md(text):
    CELLS.append({
        "cell_type": "markdown",
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "source": text.splitlines(keepends=True),
    })


def code(src, capture_figs=True):
    global _EXEC_COUNT
    _EXEC_COUNT += 1
    buf = io.StringIO()
    outputs = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pre_figs = set(plt.get_fignums())
    except Exception:
        plt = None
        pre_figs = set()

    error = None
    with contextlib.redirect_stdout(buf):
        try:
            exec(compile(src, "<cell>", "exec"), _NS)
        except Exception as e:
            error = e

    text_out = buf.getvalue()
    if text_out:
        outputs.append({
            "output_type": "stream",
            "name": "stdout",
            "text": text_out.splitlines(keepends=True),
        })

    if plt is not None and capture_figs:
        post_figs = set(plt.get_fignums())
        new_figs = sorted(post_figs - pre_figs) or sorted(post_figs)
        for fnum in new_figs:
            fig = plt.figure(fnum)
            imgbuf = io.BytesIO()
            fig.savefig(imgbuf, format="png", bbox_inches="tight", dpi=110)
            imgbuf.seek(0)
            b64 = base64.b64encode(imgbuf.read()).decode("ascii")
            outputs.append({
                "output_type": "display_data",
                "data": {"image/png": b64, "text/plain": ["<Figure>"]},
                "metadata": {"image/png": {"width": 640}},
            })
        for fnum in new_figs:
            plt.close(fnum)

    if error is not None:
        import traceback
        tb = traceback.format_exception(type(error), error, error.__traceback__)
        outputs.append({
            "output_type": "error",
            "ename": type(error).__name__,
            "evalue": str(error),
            "traceback": tb,
        })

    CELLS.append({
        "cell_type": "code",
        "execution_count": _EXEC_COUNT,
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "outputs": outputs,
        "source": src.splitlines(keepends=True),
    })

    if error is not None:
        raise error


def save(path):
    nb = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    with open(path, "w") as f:
        json.dump(nb, f, indent=1)
    print(f"Saved {path} with {len(CELLS)} cells, {_EXEC_COUNT} executed code cells")

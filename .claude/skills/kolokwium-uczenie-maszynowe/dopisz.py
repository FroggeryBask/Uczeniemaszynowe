#!/usr/bin/env python3
"""Dokleja kod ze stdin jako komórki kodu na końcu notatnika (domyślnie test3.ipynb).

Linia zawierająca tylko `#%%` rozdziela komórki (jedna komórka = jedno zadanie).
Użycie: python3 .claude/skills/kolokwium-uczenie-maszynowe/dopisz.py [plik.ipynb] <<'EOF' ... EOF
"""
import json
import sys
import uuid
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "test3.ipynb")
sys.stdin.reconfigure(encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
code = sys.stdin.read().strip("\n")
if not code.strip():
    sys.exit("pusty kod - nic nie doklejono")

if path.exists() and path.stat().st_size > 0:
    nb = json.loads(path.read_text(encoding="utf-8"))
else:
    nb = {
        "cells": [],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

blocks, current = [], []
for line in code.split("\n"):
    if line.strip() == "#%%":
        blocks.append(current)
        current = []
    else:
        current.append(line)
blocks.append(current)

added = 0
for block in blocks:
    text = "\n".join(block).strip("\n")
    if not text.strip():
        continue
    lines = text.split("\n")
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "outputs": [],
        "source": [l + "\n" for l in lines[:-1]] + [lines[-1]],
    })
    added += 1

path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"doklejono {added} komórk(i) do {path} (razem {len(nb['cells'])})")

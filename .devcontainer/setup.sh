#!/usr/bin/env bash
# .devcontainer/setup.sh
# Runs once when the dev container is created.
# Installs GNU Octave, required Octave packages, and Python dependencies.

set -euo pipefail

echo "=== Updating package index ==="
sudo apt-get update -y

echo "=== Installing GNU Octave and image/statistics packages ==="
sudo apt-get install -y --no-install-recommends \
    octave \
    octave-image \
    octave-statistics \
    octave-signal

echo "=== Installing Python 3 and pip ==="
sudo apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv

echo "=== Installing LaTeX (for report compilation) ==="
sudo apt-get install -y --no-install-recommends \
    texlive-latex-recommended \
    texlive-latex-extra \
    texlive-bibtex-extra \
    bibtex2html \
    latexmk

echo "=== Installing Python dependencies for HF inference ==="
pip3 install --upgrade pip
pip3 install -r "$(dirname "$0")/../requirements.txt"

echo ""
echo "=== Setup complete ==="
echo "  Run pipeline : octave --no-gui road_edge_detection.m"
echo "  Start HF srv : ./start_hf_server.sh"
echo "  Compile report: make pdf"

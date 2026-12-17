#!/bin/bash
# Builds a stand-alone "H3D2FBX.app" with PyInstaller (run on a Mac).
# --onedir keeps Qt as separate libraries, which is what the LGPL needs
# (users must be able to swap the Qt libraries).
set -e
cd "$(dirname "$0")"
python3 -m venv .buildenv
.buildenv/bin/pip install -r requirements.txt pyinstaller
.buildenv/bin/pyinstaller --noconfirm --windowed --onedir --name H3D2FBX \
  --collect-submodules h3d2fbx app_entry.py
echo "Done: dist/H3D2FBX.app"

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, sys

# Make 'src' importable when running from repo root without installation
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from sgs_vae_gp.sgs_core import main

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(REPO_ROOT, 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from sgs_vae_gp.cli import main

if __name__ == '__main__':
    main()

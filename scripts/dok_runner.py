#!/usr/bin/env python3
"""Thin CLI wrapper delegating to `pixelarter.dok_runner`."""

from __future__ import annotations

import sys

from pixelarter.dok_runner import main

if __name__ == "__main__":
    sys.exit(main())

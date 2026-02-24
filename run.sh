#!/usr/bin/env bash
# Quick launcher for the ENGR 408 People Counter
set -e
cd "$(dirname "$0")"
source venv/bin/activate
python main.py

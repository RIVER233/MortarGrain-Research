#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python -c 'import platform,sys; assert sys.version_info[:2]==(3,12) and platform.system()=="Linux" and platform.machine()=="x86_64", "Requires Linux x86_64 and Python 3.12"'
python -m pip install --no-build-isolation .
laguerre doctor

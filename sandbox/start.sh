#!/bin/sh
cd "$(dirname "$0")"
[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; }
[ -f keys.env ] || { cp keys.env.example keys.env; echo "填好 keys.env 再运行一次"; exit 0; }
exec .venv/bin/python -m sandbox.server "$@"

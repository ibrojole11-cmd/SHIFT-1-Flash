"""Run an offline benchmark program inside a constrained Docker container.

This is a developer evaluation tool only. The FastAPI server never executes
generated code or accepts a command from a chat request.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

IMAGES = {"python": "python:3.12-alpine", "javascript": "node:22-alpine"}
COMMANDS = {"python": ["python", "/program"], "javascript": ["node", "/program"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute an offline coding benchmark in an isolated container")
    parser.add_argument("--language", choices=sorted(IMAGES), required=True)
    parser.add_argument("--code", required=True, help="local benchmark code file")
    parser.add_argument("--timeout", type=int, default=5)
    parser.add_argument("--memory-mb", type=int, default=256)
    args = parser.parse_args()
    code = Path(args.code).resolve(strict=True)
    if args.timeout < 1 or args.timeout > 30 or args.memory_mb < 64 or args.memory_mb > 1024:
        raise SystemExit("timeout must be 1–30 seconds and memory must be 64–1024 MiB")
    command = [
        "docker", "run", "--rm", "--network=none", "--read-only", "--user=65534:65534",
        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--memory", f"{args.memory_mb}m",
        "--cpus=0.5", "--pids-limit=32", "--tmpfs", "/tmp:rw,noexec,nosuid,size=8m",
        "--mount", f"type=bind,src={code},dst=/program,readonly",
        IMAGES[args.language], *COMMANDS[args.language],
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout + 10, check=False)
    print(result.stdout[:16_000], end="")
    if result.stderr:
        print(result.stderr[:4_000])
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

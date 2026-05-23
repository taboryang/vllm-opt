"""Subprocess wrapper around llama.cpp's llama-cli binary."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path


_TIMING_PATTERNS = {
    "prompt_eval": re.compile(
        r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens"
    ),
    "eval": re.compile(r"\beval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs"),
}


def _parse_stderr_timings(stderr: str) -> dict:
    out: dict = {}
    m = _TIMING_PATTERNS["prompt_eval"].search(stderr)
    if m:
        out["prompt_eval_ms"] = float(m.group(1))
        out["prompt_eval_tokens"] = int(m.group(2))
    m = _TIMING_PATTERNS["eval"].search(stderr)
    if m:
        out["eval_ms"] = float(m.group(1))
        out["eval_runs"] = int(m.group(2))
    return out


@dataclass
class RunResult:
    text: str
    wall_seconds: float
    peak_rss_bytes: int
    prompt_eval_ms: float | None
    eval_ms: float | None
    prompt_eval_tokens: int | None
    eval_runs: int | None
    stderr_raw: str


class LlamaCppRunner:
    """Drive llama-cli as a subprocess for apples-to-apples benchmarking."""

    def __init__(
        self,
        model_path: str | Path,
        llama_cli: str = "llama-completion",
        base_flags: dict | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.llama_cli = llama_cli
        self.base_flags = base_flags or {}

    def _resolve_binary(self) -> str:
        resolved = shutil.which(self.llama_cli) or (
            self.llama_cli if Path(self.llama_cli).is_file() else None
        )
        if resolved is None:
            raise FileNotFoundError(
                f"llama-completion not found at {self.llama_cli!r}. "
                "Build llama.cpp from source with Metal — see README setup steps."
            )
        return resolved

    def run(
        self,
        prompt: str,
        max_tokens: int = 64,
        extra_flags: dict | None = None,
    ) -> RunResult:
        binary = self._resolve_binary()
        flags = {**self.base_flags, **(extra_flags or {})}
        cmd = [binary, "-m", str(self.model_path), "-p", prompt, "-n", str(max_tokens)]
        for k, v in flags.items():
            if v is True:
                cmd.append(k)
            elif v is False or v is None:
                continue
            else:
                cmd.extend([k, str(v)])

        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        wall = time.perf_counter() - t0
        stderr = proc.stderr
        timings = _parse_stderr_timings(stderr)
        # peak RSS captured via getrusage on the subprocess
        peak_rss = 0
        try:
            import resource

            peak_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            # macOS reports bytes; Linux reports KiB — normalize to bytes
            if os.uname().sysname != "Darwin":
                peak_rss *= 1024
        except Exception:
            pass

        return RunResult(
            text=proc.stdout,
            wall_seconds=wall,
            peak_rss_bytes=int(peak_rss),
            prompt_eval_ms=timings.get("prompt_eval_ms"),
            eval_ms=timings.get("eval_ms"),
            prompt_eval_tokens=timings.get("prompt_eval_tokens"),
            eval_runs=timings.get("eval_runs"),
            stderr_raw=stderr,
        )


DEFAULT_MODELS = [
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Qwen/Qwen2.5-1.5B-Instruct",
]


def convert_to_gguf(
    hf_repo_or_path: str,
    out_path: str | Path,
    converter_script: str | Path = "../llama.cpp/convert_hf_to_gguf.py",
    outtype: str = "f16",
) -> Path:
    """Wrap llama.cpp's convert_hf_to_gguf.py to produce a GGUF on disk.

    Assumes the HF model has already been downloaded (via transformers) so a
    snapshot exists under HF cache. We pass the cache path or the repo ID; the
    converter handles either.
    """
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(repo_id=hf_repo_or_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(converter_script),
        snapshot,
        "--outfile",
        str(out_path),
        "--outtype",
        outtype,
    ]
    print(f"[kvopt.llamacpp] Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"convert_hf_to_gguf.py failed (rc={proc.returncode}). "
            "Verify the llama.cpp checkout path and that its Python deps are installed."
        )
    return out_path


def _cli_convert(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert default HF models to GGUF for llama.cpp comparison."
    )
    parser.add_argument(
        "--converter",
        default="../llama.cpp/convert_hf_to_gguf.py",
        help="Path to llama.cpp's convert_hf_to_gguf.py script",
    )
    parser.add_argument("--out-dir", default="models", help="Where to write .gguf files")
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for repo in DEFAULT_MODELS:
        slug = repo.split("/")[-1].lower()
        target = out_dir / f"{slug}-f16.gguf"
        if target.exists():
            print(f"[kvopt.llamacpp] Skipping {repo}: {target} already exists.")
            continue
        convert_to_gguf(repo, target, converter_script=args.converter)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_convert(sys.argv[1:]))

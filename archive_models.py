#!/usr/bin/env python3
"""Download pinned public model repositories and selected GGUFs for offline use.

Downloads are resumable. Each file is checked against the SHA-256 published by
the Hugging Face Hub API. The model files remain ordinary files in this archive;
no runtime code from a model repository is executed.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parent
API_DIR = ROOT / "metadata" / "hub-api"

# (archive name, repo id, pinned commit, metadata filename, selected files)
# selected_files=None means the entire pinned repository snapshot.
SOURCES = [
    ("DeepSeek-V4.1-Flash-1017/source", "deepseek-ai/DeepSeek-V4.1-Flash-1017", "08c8657f02291e11b6f6b63e0e16014f8e748518", "deepseek-api.json", None),
    ("GLM-5.3-Flash/source", "zai-org/GLM-5.3-Flash", "46a050bec13002ad29ee795c16e61cf4fa3c4a9c", "glm-api.json", None),
    ("Qwen4-35B-A3B/source", "Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8", "qwen-api.json", None),
    ("Qwen4-35B-A3B/gguf", "ggml-org/Qwen4-35B-A3B-GGUF", "a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11", "qwen4-gguf.json", [
        "README.md",
        "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
        "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
        "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
        "mtp-Qwen4-35B-A3B-Q4_0.gguf",
    ]),
    ("Inkling-2-Mini/source", "thinkingmachines/Inkling-2-Mini", "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c", "inkling-orig.json", None),
    ("Inkling-2-Mini/gguf", "ggml-org/Inkling-2-Mini-GGUF", "0bdc580634ceac4c4d921f452777bf44228de9af", "inkling-meta.json", [
        "README.md", "Inkling-2-Mini-IQ4_NL.gguf", "mmproj-Inkling-2-Mini-BF16.gguf",
    ]),
    ("Qwen3.8-27B/source", "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0", "qwen38-api.json", None),
    ("Qwen3.8-27B/gguf", "ggml-org/Qwen3.8-27B-GGUF", "04022f64f79dd60cc01a1916a0021683f6bf5a06", "qwen38-meta.json", [
        "README.md", "Qwen3.8-27B-Q4_K_M.gguf", "mmproj-Qwen3.8-27B-BF16.gguf",
    ]),
    ("Gemma-4-12B-it/source", "google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d", "gemma-api.json", None),
    ("Gemma-4-12B-it/gguf", "unsloth/gemma-4-12b-it-GGUF", "fc034cfff751157913579611efad8462ac1be606", "gemma-meta.json", [
        "README.md", "gemma-4-12b-it-Q4_K_M.gguf", "mmproj-F16.gguf", "mtp-gemma-4-12b-it.gguf",
    ]),
    ("Qwen3-ASR-1.7B/source", "Qwen/Qwen3-ASR-1.7B", "7278e1e70fe206f11671096ffdd38061171dd6e5", "asr-meta.json", None),
    ("Kokoro-82M/source", "hexgrad/Kokoro-82M", "f3ff3571791e39611d31c381e3a41a3af07b4987", "kokoro-meta.json", None),
    ("Qwen3-Embedding-0.6B/source", "Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", "embed-meta.json", None),
]


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_one(job: tuple[pathlib.Path, str, int, str]) -> dict[str, object]:
    destination, url, expected_size, expected_sha = job
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.stat().st_size == expected_size:
        actual_sha = sha256(destination)
        if expected_sha and actual_sha != expected_sha:
            destination.unlink()
        else:
            return {"path": str(destination.relative_to(ROOT)), "bytes": expected_size, "sha256": actual_sha, "status": "verified-existing"}
    elif destination.exists() and destination.stat().st_size > expected_size:
        destination.unlink()

    cmd = ["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "8", "--retry-all-errors", "--retry-delay", "2", "--continue-at", "-", "--output", str(destination), url]
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    cfg_path = None
    if token:
        # Avoid putting the token in the process list.
        import tempfile
        fd, name = tempfile.mkstemp(prefix="hf-curl-", suffix=".conf")
        cfg_path = pathlib.Path(name)
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as cfg:
            cfg.write("header = \"Authorization: Bearer " + token.replace("\\", "\\\\").replace('"', '\\"') + "\"\n")
        cmd[1:1] = ["--config", str(cfg_path)]
    try:
        subprocess.run(cmd, check=True)
    finally:
        if cfg_path:
            cfg_path.unlink(missing_ok=True)

    if destination.stat().st_size != expected_size:
        raise RuntimeError(f"size mismatch for {destination}: got {destination.stat().st_size}, expected {expected_size}")
    actual_sha = sha256(destination)
    if expected_sha and actual_sha != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch for {destination}: {actual_sha} != {expected_sha}")
    return {"path": str(destination.relative_to(ROOT)), "bytes": expected_size, "sha256": actual_sha, "status": "downloaded-and-verified"}


def main() -> int:
    API_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {"archive": "offline-model-archive", "sources": [], "files": []}
    jobs: list[tuple[pathlib.Path, str, int, str]] = []

    for archive_name, repo_id, revision, metadata_name, selected in SOURCES:
        meta_path = API_DIR / metadata_name
        if not meta_path.exists():
            raise RuntimeError(f"Missing pinned Hub API metadata: {meta_path}")
        metadata = json.loads(meta_path.read_text())
        if metadata.get("id") != repo_id or metadata.get("sha") != revision:
            raise RuntimeError(f"Metadata pin mismatch for {repo_id}; refusing to download")
        siblings = {item["rfilename"]: item for item in metadata.get("siblings", [])}
        chosen = list(siblings) if selected is None else selected
        missing = [name for name in chosen if name not in siblings]
        if missing:
            raise RuntimeError(f"Files absent from pinned repo {repo_id}: {missing}")
        repo_root = ROOT / archive_name
        repo_bytes = 0
        for filename in chosen:
            item = siblings[filename]
            size = int(item.get("size", 0))
            lfs = item.get("lfs") or {}
            digest = lfs.get("sha256", "")
            encoded_path = urllib.parse.quote(filename, safe="/")
            url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{encoded_path}"
            dest = repo_root / filename
            jobs.append((dest, url, size, digest))
            repo_bytes += size
        manifest["sources"].append({"repo": repo_id, "revision": revision, "archive_path": archive_name, "license": metadata.get("cardData", {}).get("license"), "selected_files": chosen, "expected_bytes": repo_bytes})

    # Save intent and all provenance before starting long downloads.
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    failures = []
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        future_map = {pool.submit(download_one, job): job[0] for job in jobs}
        for future in concurrent.futures.as_completed(future_map):
            path = future_map[future]
            try:
                result = future.result()
                results.append(result)
                (ROOT / "progress.json").write_text(json.dumps({"completed": len(results), "total": len(jobs), "last_file": result}, indent=2) + "\n")
                print(f"[{len(results)}/{len(jobs)}] {result['status']}: {result['path']}", flush=True)
            except Exception as exc:
                failures.append({"path": str(path.relative_to(ROOT)), "error": str(exc)})
                print(f"FAILED: {path.relative_to(ROOT)}: {exc}", file=sys.stderr, flush=True)

    manifest["files"] = sorted(results, key=lambda x: str(x["path"]))
    manifest["failures"] = failures
    manifest["verified_bytes"] = sum(int(x["bytes"]) for x in results)
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (ROOT / "SHA256SUMS").open("w") as checksums:
        for item in sorted(results, key=lambda x: str(x["path"])):
            checksums.write(f"{item['sha256']}  {item['path']}\n")
    print(f"Verified {len(results)}/{len(jobs)} files; {manifest['verified_bytes']} bytes; failures={len(failures)}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

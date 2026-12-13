# Offline open-weight model archive

This archive holds the full pinned source checkpoints for DeepSeek V4.1 Flash,
GLM-5.3-Flash, Qwen4-35B-A3B, Qwen3.8-27B, Gemma 4 12B, Inkling 2 Mini, and
the Qwen ASR, Qwen embedding, and Kokoro utility models. It also holds selected
Q4 GGUF variants for the four consumer models, including vision projectors and
the small MTP sidecars needed by those variants.

## Provenance and integrity

- `manifest.json` records each repository, pinned commit, selected files, and
  expected size. The completed manifest also records locally verified hashes.
- `metadata/hub-api/` contains the Hub metadata snapshots used to choose files.
- `SHA256SUMS` is generated after downloads. Verify with:

  ```bash
  cd /home/elink/Work/offline-model-archive
  sha256sum -c SHA256SUMS
  ```

- Model repository README and license files are kept alongside each source
  snapshot. Review the license in the model's `source/` directory before reuse.
- No repository code is executed by the downloader. The large model checkpoints
  are kept as supplied; the GGUFs are separate, pinned quantizations.

## Download and resume

`archive_models.py` uses only the saved Hub metadata and the pinned commit IDs.
It resumes partial transfers and verifies Hugging Face Hub SHA-256 values for
large-file storage objects. Public text files without a published Hub SHA-256
are still hashed locally. It can be rerun to resume or re-check downloads.

The archive is intended to work with the network disconnected after download.
For Transformers clients, set the offline switches and load from the local
`source/` directory rather than a repository name:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
```

The GGUFs can be opened by a compatible local llama.cpp build using their local
paths; no Hugging Face lookup is needed. Keep all shard parts and their matching
projector/sidecar in the same model directory.

## Size plan

The pinned snapshots and selected GGUF files total approximately 1,139,320,000,000
bytes (about 1.14 TB decimal / 1.06 TiB). This includes full source weights in
addition to the consumer GGUF copies. A separate backup is still needed for
protection against disk failure.

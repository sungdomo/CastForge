# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 1.0.x   | :white_check_mark: |

## Input Hardening Guarantees

CastForge is designed to safely process untrusted model artifacts (`.mlir`, `.safetensors`,
`.gguf`, `.onnx.json`, and `.json`):

1. **Checked Dimension & Byte-Offset Arithmetic**: Tensor element counts and byte offsets are
   validated using checked integer arithmetic (`checked_mul` / `checked_add`) with a hard cap of
   `TensorType::MAX_TENSOR_ELEMENTS` (`1,000,000,000` elements) and a 100 MiB header limit on
   `.safetensors` metadata.
2. **Bounded Region Recursion Depth**: The MLIR parser enforces `MAX_REGION_NESTING_DEPTH` (`64`)
   to prevent call-stack exhaustion on deeply nested regions.
3. **Panic-Safe C FFI Boundary**: All `extern "C"` entry points in `src/ffi.rs` wrap execution in
   `std::panic::catch_unwind` to guarantee that panics never cross FFI boundaries.

## Verifying Release Artifacts

Each tagged release archive (`castforge-<tag>-<target>.tar.gz`) and Python wheel (`*.whl`) published
by `.github/workflows/release.yml` ships with a matching `.sha256` checksum file and a GitHub
Artifact Attestation (SLSA build provenance) minted via GitHub OIDC.

1. **Verify the SHA-256 checksum**:
   Download the artifact (`.tar.gz` or `.whl`) and its `.sha256` file from the GitHub Release,
   then run:

   ```sh
   shasum -a 256 -c castforge-<tag>-<target>.tar.gz.sha256
   shasum -a 256 -c <wheel-filename>.whl.sha256
   ```

2. **Verify the GitHub build provenance attestation**:
   Using the [GitHub CLI](https://cli.github.com/) (`gh`), verify that the archive or wheel was
   built by the official `sungdomo/CastForge` release workflow:

   ```sh
   gh attestation verify castforge-<tag>-<target>.tar.gz --repo sungdomo/CastForge
   gh attestation verify <wheel-filename>.whl --repo sungdomo/CastForge
   ```

   For example, for a Linux `x86_64` archive:

   ```sh
   gh attestation verify castforge-v1.0.1-x86_64-unknown-linux-gnu.tar.gz \
     --repo sungdomo/CastForge
   ```

   A passing verification exits with status `0` and reports the verified repository, release tag,
   and workflow path (`.github/workflows/release.yml`).

## Reporting a Vulnerability

If you discover a security vulnerability (such as an out-of-bounds read, integer overflow, or
unbounded allocation triggered by malformed input), please report it privately via GitHub Security
Advisories on the repository rather than opening a public issue.

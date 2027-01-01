# Contributing to AtlasEngine

Thank you for your interest in contributing to **AtlasEngine**!

## License Agreement

By submitting a pull request, patch, or other contribution to this repository, you agree that your contribution will be licensed under the repository's [LICENSE](LICENSE) (`MITNC-1.1` / `LicenseRef-MITNC-1.1`).

Please do **not** copy or vendor GPL/AGPL or non-commercial third-party source code directly into this repository. External copyleft tools (such as FAST-LIVO2 or LiDAR HBA) must remain decoupled via CLI / subprocess boundaries and documented in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

## Development Workflow

1. Fork the repository and create a feature branch from `main`.
2. Make focused, well-tested changes.
3. Run the verification suite before opening a PR:
   ```bash
   # Backend unit tests
   PYTHONPATH=backend pytest backend/tests/ -q

   # Frontend type-check & production build
   cd frontend && npm ci && npm run build
   ```
4. Never commit private datasets, raw rosbags, scene photographs, credentials, or machine-specific paths (`.env`, local absolute paths, private IPs).

# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in AtlasEngine (for example, path traversal in file uploads/downloads, command injection in pipeline arguments, or unsafe deserialization), please **do not** open a public GitHub issue.

Instead, report it privately via GitHub Security Advisories on this repository or contact the maintainers at **security@atlas3d.ai**.

Please include:
- A clear description of the vulnerability and affected files/endpoints.
- Minimal reproduction steps or proof-of-concept.
- Any suggested remediation.

We will acknowledge receipt promptly and coordinate a fix before public disclosure.

## Deployment Note

The AtlasEngine reconstruction workbench is designed for **local or trusted LAN workstation** deployment. Do not expose the FastAPI backend (`:8000`) or Vite dev server directly to the public internet without authentication, TLS, and network isolation.

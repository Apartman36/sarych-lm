# Security Policy

## Supported Versions

Only the latest release on `main` receives security fixes and updates:

| Version | Supported |
| ------- | --------- |
| `0.4.x` | Yes |
| `<= 0.3.x` | No |

## Threat Model & Protections

- **Safe checkpoint deserialization (`weights_only=True`):** `sarych.checkpoint.load_checkpoint_file`, `load_checkpoint`, `load_model_from_checkpoint`, and all generation/diagnostic CLIs load PyTorch checkpoints with `weights_only=True` by default. RNG states are serialized using pure Python primitives and tensors so resume remains deterministic without arbitrary pickle execution. Loading pre-hardening legacy checkpoints requires explicit opt-in (`allow_unsafe_legacy=True` or `--allow-unsafe-checkpoint`) and should only be used on trusted files.
- **Offline-first training and evaluation:** Dataset preparation, training, SFT filtering, evaluation, and unit tests do not call external APIs or download data automatically. Optional TinyStories downloads are strictly explicit (`scripts/download_tinystories.py`) and enforce `https://` URLs.
- **Safe YAML and shell handling:** Configuration loading uses `yaml.safe_load`, and helper sync scripts pass paths via positional arguments without interpolating untrusted strings into shell commands.

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately via GitHub Private Vulnerability Reporting rather than opening a public issue:

- **Private Advisory Form:** https://github.com/Apartman36/sarych-lm/security/advisories/new
- **Published Advisories:** https://github.com/Apartman36/sarych-lm/security/advisories

When reporting, please include:

- Step-by-step reproduction details or proof of concept
- Affected module or script (e.g., `sarych/checkpoint.py`, `sarych/train.py`, `scripts/...`)
- Python and PyTorch versions, plus relevant CLI flags or config snippets

## Response Timeline & Coordinated Disclosure Policy

- **Initial acknowledgement:** within **48 hours** of receipt
- **Triage & severity assessment:** within **5 business days**
- **Coordinated disclosure window:** **90 days** from the initial report, or earlier by mutual agreement once a patch is published
- **Remediation:** Confirmed vulnerabilities are patched privately via GitHub Security Advisories, merged to `main`, and credited to the reporter upon request

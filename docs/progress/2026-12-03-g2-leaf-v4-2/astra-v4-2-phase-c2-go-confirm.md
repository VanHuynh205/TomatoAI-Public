<!-- Verified Codex CLI Review Header
Model: gpt-6.2-astra
Reasoning effort: high
Service tier: default (non-Fast)
Sandbox: read-only
Session ID: 01a2387e-7ff7-7060-9e06-02bc5d1d9c24
-->

- Cache regression passed in memory. Missing `npy_sha256`, tampered bytes, or a conflicting experiment or epoch forces recomputation. Epoch matching uses numeric equality (`8.0 == 8`).
- Resume regression and notebook-order test passed. The helper and shipped Cell 3 require a `gates` dict with verdict `GO`, literal `False` for replay, and strict integer epochs matching `prev_epoch` for both arms. Cell 3 restores both arms as needed and verifies both `last.pt` hashes before Control starts.

**GO_LAUNCH_PILOT**
# Redactions

Copies of files from the training machine have had host-specific strings replaced so that no server address, account name or home path is published. The kinds of string replaced are: a server address, an account name, a home-directory prefix, a GPU UUID, one internal review-note file name and two internal folder or method labels (each named in the rows below). No technical content changed: no logic, number, key or hash field was altered; JSON files still parse and the Python file still compiles. Original hashes are those of the unredacted source files, re-computed on 13 Nov 2026. Hash fields inside the JSON files were left as originally recorded, so they describe the unredacted originals.

| File | Original sha256 | Redacted sha256 | Replaced |
|---|---|---|---|
| `experiments/final_protocol_v3.json` | `304d11814d8f52aec21cda1bea5bcfc0b8f8ea309e61781293cd60c862bb38ed` | `a4e268252a014229064f7ae426d50f43f60a4d603f1a24508bed98fbb831c558` | the GPU host address -> `<GPU_HOST>`; the account name -> `<USER>` |
| `experiments/x1_protocol_v2.json` | `6390994a878422a1079cadeb42308fc89c868b41902fc0a3a8d699004ce9e9b3` | `453c4013dc62935a221e55fc86cfd1202cad06c0dd98c9665fd58933c33ba471` | the GPU host address -> `<GPU_HOST>`; the account name -> `<USER>`; the GPU UUID -> `<GPU_UUID>`; an internal review-note file name in the `reason` field -> `external-review-x1-plan-2026-11-01.md` |
| `scripts/release_p1.py` | `7c81db4a8d3e100da12c48cdcb3986ca0bbc3d48fa462ca8a3aba918c5022b88` | `b8cbc37e838a740c2b3c1e20c7d07f7435ae2f897a7d0fbee34bf5c4513c1630` | the host home directory prefix (including the username) -> `<HOME>` |
| `experiments/l1_protocol.json` | `b05689a738fde3afd3f90acd4eb5dec2319cc1b2ba553b4ae44911fcaf550c8e` | `e54d815e6c6207b38cf471d3ad6c3c00312ca065d64f5c98fbe4ebb4766f726b` | the wording about personal remote-login authentication -> `<private access>` |
| `scripts/prepare_groups.py` | `81827339003a17fb20b4109fa895524f05748e71194f9622b036dbe5d9791b2c` | `1c1158bc0a7852d9f333d800a78fcfa032188da78163d90c62d833cc032eeb91` | two internal labels were renamed: a candidate-method label -> `transform_probe` and an input folder -> `planning-evidence/transform-audit-20261031/` (they affect only those two strings) |

## Wording-only edits and additions (13 Nov 2026, not redactions)
Docstring and label wording in scripts that are not part of the inference files, and two added files. `inference_script.py`, `inferencescript.py` and `deepfake_core_x1.py` are not touched here. "Before" is the file as shipped in the previous archive (or the project file for added files); "after" is the file in this archive. The hash fields recorded in `provenance.json` describe the earlier files, so they differ from these for the two edited scripts.

| File | sha256 before | sha256 after | Change |
|---|---|---|---|
| `deepfake_core.py` | `2342ba2a65c11d92920d0075d41c70f29cb0110b83c055c71e2ac8002c2d547c` | `0ef266d543acfbd5c656acadb13467678d1f9afa50b76eeeb91e192b934ae0f8` | default value of the `purpose` label of `save_bundle` (every caller in the archive passes `purpose` explicitly, so no run is affected) |
| `scripts/train_final_v3.py` | `007c57d756c2b476d966a024c442766ca134286ba0cfcac8cf479a8179ae66da` | `59e3e3dbea2afc940fea29c558ff14ecb4829e1a2faf1cde35669a166804f947` | second docstring line (reference to an earlier internal script) removed; no code changed |
| `scripts/gradcam_v1.py (added)` | `83d550299fc868d2b89b8746d3e8dd2fa440e599e0df3323d46d2fd7e287d309` | `4225565991a89ca14f7f270efd91aa7b7abb0500f63bedf4f18f36ffd0d6b0e1` | the script that computed the Grad-CAM maps of the report, added to the archive; one path changed: the selection file is read from `experiments/gradcam_selection_v1.json` (the job archive it ran from had it in the root) |
| `experiments/gradcam_selection_v1.json (added)` | `d373dc2f06c89e113e8c9576460e63d891c564850ad3d6de409bbd74aa2a349b` | `d373dc2f06c89e113e8c9576460e63d891c564850ad3d6de409bbd74aa2a349b` | the fixed list of twelve development-pool image ids read by `scripts/gradcam_v1.py`, byte-identical to the project file |

`LICENSE` (MIT) is also added.

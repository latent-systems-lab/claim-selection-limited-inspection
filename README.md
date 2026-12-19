# Claim selection under limited inspection

Reproducibility package for *On Shaping LLM Output Reliability through Claim Selection and Limited Inspection*. The manuscript is maintained separately. This repository contains the study code, frozen prompts and request manifest, benchmark pools, archived raw model responses, review annotations, and compact reference outputs.

## Submission version

For peer review, use the frozen [`v1.0.0-submission`](https://github.com/latent-systems-lab/claim-selection-limited-inspection/releases/tag/v1.0.0-submission) pre-release. This tag identifies the submission snapshot; subsequent changes on `main` may differ.

```bash
git clone --branch v1.0.0-submission --depth 1 https://github.com/latent-systems-lab/claim-selection-limited-inspection.git
```

## Contents

- `src/` and `study/`: analysis, validation, dataset loading, and experiment execution code.
- `prompts/`: frozen prompt texts addressed by content hash.
- `configs/manifests/`: frozen request manifest, checksum, and stronger-model pool selection.
- `configs/request_specs/`: archived request specifications. `configs/frozen_primary.yaml` and the `feverous_*.yaml` / `scifact_*.yaml` files describe the primary, scaling, robustness, replication, and artifact-size configurations; `models.yaml` and `audit_policies.yaml` define shared model and policy settings.
- `data/pools/`, `data/responses/`, and `data/recovered/`: benchmark pools, historical and factorial raw responses, and recovered pool records. Original response files and serialized research identifiers are preserved unchanged.
- `data/annotations/`: post hoc source–output fidelity review of 236 changed units.
- `data/reference/`: printed numeric table values and preparation provenance used by validation.
- `scripts/` and `tests/`: reproduction, validation, post-hoc analysis, and tests.
- `results/reference/`: small reference tables and checks for comparison. Generated workflow outputs are written to `results/reproduced/` and ignored by version control.

## Reproduce offline

Use Linux or WSL with Python 3.10 or later (the workflow and `scripts/posthoc` use POSIX-only modules and do not run natively on Windows or macOS). Install the pinned reproduction dependencies, then run:

```bash
python -m pip install -r requirements-reproduction.txt
python scripts/reproduce_all.py --no-resume
```

This workflow uses archived responses and makes no provider calls. It recomputes the analyses with the preserved 10,000-replay and 10,000-bootstrap settings and checks 136 displayed numeric values against `data/reference/main_table_reference_values.csv`; the `main_tables` stage fails on any mismatch. Outputs and logs go under `results/reproduced/`.

`requirements.txt` lists unpinned minimum versions for development only. Run the tests with:

```bash
python -m pip install -r requirements-test.txt
PYTHONPATH=. python -m pytest -q tests study scripts/posthoc
```

## Notes on contents

- `configs/*.yaml` archive the settings used for data collection (including rate limits and retry settings); they are not used by the offline workflow. `scifact_natural_replication.yaml` lists a second model, but no SciFact response from Gemini is archived.
- `pilot_artifacts_raw.jsonl` under `data/pools/` and `raw_model_outputs.jsonl` under `data/responses/historical/` are identical copies kept because both locations are read by the code; `feverous_claims.parquet` is likewise shared by three FEVEROUS blocks.
- For the FEVEROUS `scaling` and `full_model` blocks, pool records exist only in the form recovered from archived prompts (`data/recovered/`, 320 records).
- `scripts/bootstrap_paired_effects.py` and `scripts/compute_targeted_composition_frontier.py` are standalone analyses and are not part of `reproduce_all.py`; `scripts/recover_prompt_metadata.py` documents how the recovered records were derived from the original collection directory layout.

## Data sources and terms

- **FEVEROUS** (Aly et al., 2021). Pools, prompts and some model responses contain claims and evidence text from FEVEROUS, whose annotations incorporate Wikipedia material. They are available under the terms of the respective Wikipedia articles or, where those are unavailable, CC BY-SA 3.0: <https://fever.ai/download/feverous/license.html>. Derived material in this repository remains subject to these terms.
- **SciFact** (Wadden et al., 2020). Claims and evidence annotations are CC BY 4.0 and corpus abstracts ODC-By 1.0: <https://github.com/allenai/scifact/blob/master/LICENSE.md>. The pools contain claim text and sentence identifiers, not abstract text.
- **Model responses** were generated with OpenAI models and, for one historical block of 80 responses, Gemini 3.5 Flash; the providers' terms apply: <https://openai.com/policies/services-agreement/>, <https://ai.google.dev/gemini-api/terms>.
- Exact upstream dataset revisions are not recorded in the archived loader metadata. The post hoc fidelity review does not establish independent human adjudication.

## License

The project code is released under the Apache License 2.0 (see `LICENSE`). The license applies to the code only and is not applied to the data archive as a whole. FEVEROUS and SciFact material, including fragments quoted in pools, prompts and model responses, remains under the terms of its sources described above. Archived model responses are also subject to the providers' terms.

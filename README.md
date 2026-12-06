# PatientFlowSynth

PatientFlowSynth tests AI agents that read FHIR patient records. It creates
matched versions of a patient chart with supporting, refuting, missing, or
conflicting evidence, then checks the agent's answers, citations, and searches.

Code accompanying **PatientFlowSynth: Evaluating FHIR Agents with Matched Patient
Charts**, accepted to the ML4H 2026 Proceedings Track.

[Read the paper](https://arxiv.org/abs/2611.31521) · [2-minute video overview](https://github.com/anthony-c-cuturrufo/PatientFlowSynth/releases/tag/overview-v1.0.0) · [Get the data](#get-the-data) · [Citation](#citation)

This repository contains the source code, a runnable demo, and tests. It includes
chart generation, verification, scoring, and agent execution. The CLI generates
depth-one/two tasks; the depth-three builder is available through the Python API.

## Quick Start

Requires Python 3.11 or newer. From a clone of this repository:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'

patientflowsynth compile examples/demo_patient.json work/demo/release --seed 31
patientflowsynth verify work/demo/release
patientflowsynth prepare work/demo/release work/demo/runtime
patientflowsynth run work/demo/release work/demo/runtime work/demo/episodes.jsonl \
  --adapter reference --limit 8
patientflowsynth summarize work/demo/release work/demo/runtime work/demo/episodes.jsonl
```

The fabricated demo creates 80 tasks across 32 chart variants. The commands above
check eight tasks using reference answers, with no API key needed. To run all 80,
omit `--limit` and choose a new output file.

## Get the Data

Download the paper's training/development data: 191 patients and 15,280 tasks.
The 34-patient test set is kept private.

```bash
python scripts/download_data.py --output data/paper
patientflowsynth verify data/paper/release
```

Use `data/paper/release` instead of `work/demo/release` in the commands above,
with a fresh runtime directory. See [dataset details](docs/dataset.md), or
[generate new Synthea patients](docs/generate_data.md).

## Using Your Own Data or Agent

`compile` accepts a FHIR Bundle JSON file or a directory of single-patient bundles.
It builds tasks from the eligible records it finds.

To use your own agent:

```bash
patientflowsynth run work/demo/release work/demo/runtime work/demo/baseline.jsonl \
  --adapter my_agent:make_agent --limit 8
```

Define `make_agent()` in an importable `my_agent` module to return an
`AgentAdapter`. See the [runtime guide](docs/runtime.md) for the agent interface,
tool calls, and scoring details.

## Development

```bash
python -m pytest
ruff check .
```

Tests run offline. For locked dependencies, use `uv sync --extra dev --locked`
and prefix commands with `uv run`.

## Citation

If you use PatientFlowSynth in your research, please cite the
[ML4H 2026 paper](https://arxiv.org/abs/2611.31521).

```bibtex
@inproceedings{cuturrufo2026patientflowsynth,
  title     = {{PatientFlowSynth}: Evaluating {FHIR} Agents with Matched Patient Charts},
  author    = {Cuturrufo, Anthony and Ghosh, Ratul and Khatwani, Devashish and Kenthapadi, Krishnaram},
  booktitle = {Machine Learning for Health (ML4H)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {346},
  year      = {2026},
  url       = {https://arxiv.org/abs/2611.31521}
}
```

GitHub citation metadata is in [CITATION.cff](CITATION.cff).

## License

Code is licensed under [Apache-2.0](LICENSE).

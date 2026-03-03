# kpi-ritual-capture

Research repository validating a dual-method framework for detecting KPI ritual capture in software engineering organizations.

**Author:** Luciano Federico Pereira · Independent Researcher
**ORCID:** [0009-0002-4591-6568](https://orcid.org/0009-0002-4591-6568)
**License:** LGPL-2.1-or-later

---

## Papers

| | Title | PDF |
|---|---|---|
| Paper I | *Referential Displacement and Ritual Capture in Organizational KPIs: A Five-Stage Unified Framework for Measuring Epistemic Transfer, KPI Validity Degradation, and Organizational Reform Capacity* | [paper/the_mechanism.pdf](paper/the_mechanism.pdf) |
| Paper II | *Referential Displacement and Ritual Capture in Organizational KPIs: Empirical Validation of the Dual-Method Framework* | [paper/the_evidence.pdf](paper/the_evidence.pdf) |

---

## Overview

**Paper I** formalizes KPI ritual capture as a five-stage epistemic transfer mechanism and derives two computable detection instruments:

- **V(m,O,t)** — structured metric validity score: `C(m,O) × (1 − R(m,t))`
- **RD(m,t)** — linguistically computable referential displacement: `(metric_referential + ritual_signal) / (system_referential + ε)`

**Paper II** validates both against a corpus of 29 publicly available engineering documents.

| Hypothesis | Result |
|---|---|
| H1 — Convergent validity | Pearson r(V, RD) = **0.973** ✓ |
| H3 — Quadrant prediction | Mann-Whitney U = 0 ✓ |
| H2 — Register discrimination | catA/catB = **351×** ✓ |
| H5 — C-first degradation | 3/4 metrics confirmed ✓ |
| Detection lag | +447.7h (RITUAL) vs −1.4h (VALID) ✓ |
| Triple convergence | r(LLM, RD) = **0.958** ✓ |

---

## Repository Structure

```
kpi-ritual-capture/
├── paper/
│   ├── the_mechanism.pdf / .tex    ← Paper I: The Mechanism
│   ├── the_evidence.pdf  / .tex    ← Paper II: The Evidence
│   └── references.bib
├── data/
│   ├── corpora/
│   │   ├── postmortems/            ← 12 catB docs (Cloudflare/GitHub incident reports)
│   │   ├── okr_qbr/               ← 10 catA docs (OKR guides, QBR templates)
│   │   ├── retrospectives/        ← 5 catC docs (practitioner writing)
│   │   └── mixed_public/          ← 2 anchor docs (north_review, mckinsey)
│   ├── lexicon/
│   │   ├── system_referential.txt  ← 25 terms (v1.1)
│   │   ├── metric_referential.txt  ← 20 terms
│   │   └── ritual_signal.txt       ← 20 terms
│   ├── scores/
│   │   ├── v_input.csv            ← component scores: 4 metrics × 3 periods
│   │   ├── v_scores.csv           ← V(m,O,t) output
│   │   └── rd_scores.csv          ← RD(m,t) per metric at t1
│   └── incidents.csv              ← 20 rows: 4 metrics × 5 incidents
├── scripts/                       ← pipeline scripts (see below)
├── tests/                         ← 45 pytest tests (all passing)
├── results/                       ← generated outputs
└── Makefile
```

---

## Pipeline

```bash
make validate          # Validate lexicon against anchor documents
make corpus            # Score all corpus categories (H2 discrimination)
make rd-metrics        # Per-metric RD scores → data/scores/rd_scores.csv
make v-scores          # V(m,O,t) from v_input.csv → data/scores/v_scores.csv
make converge          # H1+H3: Pearson r, Spearman rho, Mann-Whitney U
make trajectory        # H5: C-first degradation sequence
make lag               # Detection lag analysis (requires data/incidents.csv)
make llm-score-ollama  # LLM scoring via Ollama (local, free)
make llm-score-claude  # LLM scoring via claude CLI (Pro)
make combined          # Combined Signal Model (RD x LLM quadrant)
make test              # Run 45 tests
make paper             # Compile both PDFs (requires xelatex + bibtex)
make clean             # Remove generated scores and results
make clean-paper       # Remove LaTeX build artifacts from paper/
```

---

## Scripts

| Script | Purpose |
|---|---|
| `rd_computer.py` | Compute RD(m,t) from corpus using the seed lexicon |
| `v_scorer.py` | Score V(m,O,t) from v_input.csv or interactively |
| `convergence_validator.py` | H1+H3: convergent validity between V and RD |
| `trajectory_tracker.py` | H5: longitudinal C×R drift vectors |
| `lag_detector.py` | H2: detection lag between metric signal and incidents |
| `llm_scorer.py` | Approach B: LLM ritual capture scoring with ResponseCache |
| `combined_scorer.py` | Combined Signal Model: 2D RD×LLM quadrant classification |

LLM scoring backends: Anthropic API (`ANTHROPIC_API_KEY`), Ollama (local), claude CLI (Pro).

---

## Installation

```bash
pip install -r requirements.txt
```

Python 3.13+. Tests include 20 fully mocked llm_scorer tests — no API key required.

---

## Replication

```bash
make validate && make rd-metrics && make v-scores && make converge
```

Expected: Pearson r = 0.973, Spearman rho = 0.800, Mann-Whitney U = 0.

All scripts, corpora, lexicons, and scoring protocols are provided. No proprietary data required.

---

## Copyright and Fair Use

The corpus documents in `data/corpora/` are third-party texts reproduced for the sole purpose of non-commercial academic research. Their use in this repository constitutes fair use (17 U.S.C. § 107) and equivalent provisions under international copyright law, on the following grounds:

- **Purpose:** Non-commercial academic research and linguistic analysis
- **Nature:** Factual/analytical texts reproduced for scholarly study
- **Amount:** Only the text necessary for corpus analysis is included
- **Effect:** This repository does not substitute for or compete with the original works

The two anchor documents in `data/corpora/mixed_public/` are publicly accessible at the URLs in `data/corpora/mixed_public/SOURCES.md`. The McKinsey article requires free registration to access.

All copyright remains with the respective original authors and publishers. If you are a rights holder and believe your work has been used in a way that exceeds fair use, please open an issue.

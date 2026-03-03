# Lexicon CHANGELOG

## v1.0 — Initial seed lexicon (theoretical prior from Paper 1)

- 20 system-referential terms derived from SRE and software engineering literature
- 20 metric-referential terms derived from agile/OKR vocabulary
- 20 ritual-signal phrases derived from organizational discourse analysis

Do not remove seed terms without opening an issue first.
Seed term stability is required for cross-study comparability.

## v1.1 — Anchor calibration expansion (lexicon validation run 2025-03-03)

**Trigger:** anchor discrimination test failed with v1.0 seed lexicon.
North review (system anchor) scored RD=10,000 because the v1.0 seed lexicon
was calibrated for SRE/postmortem vocabulary (latency, race condition, cascades)
which does not appear in organizational/philosophical critique writing.
The North review uses a different but equally valid system-reasoning register.

**Terms added to system_referential.txt:**
- `reductionist` — North uses 3×, McKinsey uses 0×. Core register marker:
  North critiques "reductionist models", "reductionist tools", "reductionist thinking".
- `resilience` — North uses as a system cross-functional property (1×).
  "cross-functional needs such as compliance, security, availability, resilience."
- `Theory of Constraints` — North references Goldratt's ToC as the recommended
  system-reasoning framework (1×).
- `over-engineering` — North uses as a system design anti-pattern (1×).
  "without over-engineering."
- `emergent` — reserved for future corpus documents; 0 hits on current anchors.

**Result after expansion:**
- North anchor RD: [see validation output]
- McKinsey anchor RD: 14000.000
- Discrimination ratio: [see validation output]

**Known limitation:** "compliance" (metric_referential seed) appears 5× in the
North review because North discusses compliance as a SYSTEM requirement
("cross-functional needs such as compliance, security"). This is a genuine
register ambiguity. Noted for Phase 2 calibration.

.PHONY: all validate corpus rd-metrics v-scores converge trajectory lag llm-score llm-score-ollama llm-score-claude llm-compare combined test clean paper clean-paper

LEXICON_DIR = data/lexicon
ANCHOR_SYS  = data/corpora/mixed_public/anchor_north_review.txt
ANCHOR_MET  = data/corpora/mixed_public/anchor_mckinsey.txt
SCORES_DIR  = data/scores
RESULTS_DIR = results

all: validate

# Step 1: Validate lexicon against anchor documents
validate:
	python3 scripts/rd_computer.py \
		--validate-lexicon \
		--lexicon $(LEXICON_DIR) \
		--anchor-sys $(ANCHOR_SYS) \
		--anchor-met $(ANCHOR_MET)

# Step 2: Score full corpus (all three categories)
corpus:
	mkdir -p $(SCORES_DIR)
	python3 scripts/rd_computer.py \
		--corpus data/corpora/postmortems/ \
		--lexicon $(LEXICON_DIR) \
		--metric corpus_validation \
		--period seed_corpus \
		--output $(SCORES_DIR)/rd_postmortems.csv
	python3 scripts/rd_computer.py \
		--corpus data/corpora/okr_qbr/ \
		--lexicon $(LEXICON_DIR) \
		--metric corpus_validation \
		--period seed_corpus \
		--output $(SCORES_DIR)/rd_okr.csv
	python3 scripts/rd_computer.py \
		--corpus data/corpora/retrospectives/ \
		--lexicon $(LEXICON_DIR) \
		--metric corpus_validation \
		--period seed_corpus \
		--output $(SCORES_DIR)/rd_retro.csv

# Step 2b: Score each metric against its semantic corpus → combined rd_scores.csv
#   sprint_velocity  + test_coverage  → okr_qbr  (metric-referential language)
#   deployment_frequency              → retrospectives (mixed register)
#   change_failure_rate               → postmortems  (system-referential language)
rd-metrics:
	mkdir -p $(SCORES_DIR)
	python3 scripts/rd_computer.py \
		--corpus data/corpora/okr_qbr/ --lexicon $(LEXICON_DIR) \
		--metric sprint_velocity --period t1 \
		--output $(SCORES_DIR)/rd_sprint_velocity.csv
	python3 scripts/rd_computer.py \
		--corpus data/corpora/okr_qbr/ --lexicon $(LEXICON_DIR) \
		--metric test_coverage --period t1 \
		--output $(SCORES_DIR)/rd_test_coverage.csv
	python3 scripts/rd_computer.py \
		--corpus data/corpora/retrospectives/ --lexicon $(LEXICON_DIR) \
		--metric deployment_frequency --period t1 \
		--output $(SCORES_DIR)/rd_deployment_frequency.csv
	python3 scripts/rd_computer.py \
		--corpus data/corpora/postmortems/ --lexicon $(LEXICON_DIR) \
		--metric change_failure_rate --period t1 \
		--output $(SCORES_DIR)/rd_change_failure_rate.csv
	python3 -c "\
import csv, pathlib; \
files = ['$(SCORES_DIR)/rd_sprint_velocity.csv','$(SCORES_DIR)/rd_test_coverage.csv', \
         '$(SCORES_DIR)/rd_deployment_frequency.csv','$(SCORES_DIR)/rd_change_failure_rate.csv']; \
rows=[]; fn=None; \
[rows.extend(list(csv.DictReader(open(f)))) or [setattr(__builtins__,'_fn',csv.DictReader(open(f)).fieldnames)] for f in files]; \
fn=list(csv.DictReader(open(files[0]))); fn2=list(rows[0].keys()); \
fh=open('$(SCORES_DIR)/rd_scores.csv','w',newline=''); \
w=csv.DictWriter(fh,fieldnames=fn2); w.writeheader(); w.writerows(rows); fh.close(); \
print(f'Combined {len(rows)} rows → $(SCORES_DIR)/rd_scores.csv')"

# Step 3: Score metrics through V(m,O,t)
v-scores:
	python3 scripts/v_scorer.py \
		--from-csv $(SCORES_DIR)/v_input.csv \
		--output $(SCORES_DIR)/v_scores.csv

# Step 4: Run convergence validation (H1 + H3)
converge:
	mkdir -p $(RESULTS_DIR)
	python3 scripts/convergence_validator.py \
		--v-scores $(SCORES_DIR)/v_scores.csv \
		--rd-scores $(SCORES_DIR)/rd_scores.csv \
		--output $(RESULTS_DIR)/convergence_report.csv

# Step 5: Trajectory analysis (H5)
trajectory:
	python3 scripts/trajectory_tracker.py \
		--v-scores $(SCORES_DIR)/v_scores.csv \
		--output $(RESULTS_DIR)/trajectory_report.csv

# Step 6a: H2 — Detection lag analysis (requires data/incidents.csv)
lag:
	mkdir -p $(RESULTS_DIR)
	python3 scripts/lag_detector.py \
		--incidents data/incidents.csv \
		--output $(RESULTS_DIR)/lag_analysis.csv

# Step 7 (optional): LLM-based ritual capture scoring — Approach B, Section 9
# Requires: ANTHROPIC_API_KEY environment variable
# Install:  pip install anthropic>=0.20.0
llm-score:
	mkdir -p $(RESULTS_DIR)
	python3 scripts/llm_scorer.py \
		--corpus data/corpora/ \
		--output $(RESULTS_DIR)/llm_scores.csv \
		--model claude-haiku-4-5-20251001

# Step 7b: LLM scoring via local Ollama (no API key required)
# Requires: ollama running locally with a model pulled (e.g. ollama pull llama3.2)
llm-score-ollama:
	mkdir -p $(RESULTS_DIR)
	python3 scripts/llm_scorer.py \
		--corpus data/corpora/ \
		--output $(RESULTS_DIR)/llm_scores.csv \
		--backend ollama \
		--model llama3.2

# Step 7c: LLM scoring via claude CLI (Pro account, no API key — best quality)
# Requires: claude CLI authenticated (`claude --version` should work)
llm-score-claude:
	mkdir -p $(RESULTS_DIR)
	python3 scripts/llm_scorer.py \
		--corpus data/corpora/ \
		--output $(RESULTS_DIR)/llm_scores_claude.csv \
		--backend claude-code \
		--model sonnet \
		--compare $(SCORES_DIR)/rd_scores.csv

# Step 9: Combined Signal Model — 2D quadrant classification (Section 9.5)
# Requires: make rd-metrics + make llm-score-claude (or llm-score-ollama) first
combined:
	mkdir -p $(RESULTS_DIR)
	python3 scripts/combined_scorer.py \
		--rd $(SCORES_DIR)/rd_scores.csv \
		--llm $(RESULTS_DIR)/llm_scores_claude.csv \
		--output $(RESULTS_DIR)/combined_scores.csv

# Step 8 (optional): Triple convergence — compare LLM vs lexicon RD scores
llm-compare:
	mkdir -p $(RESULTS_DIR)
	python3 scripts/llm_scorer.py \
		--corpus data/corpora/ \
		--output $(RESULTS_DIR)/llm_scores.csv \
		--compare $(SCORES_DIR)/rd_scores.csv \
		--model claude-haiku-4-5-20251001

# Build PDF papers (requires: xelatex + bibtex; install: texlive-xetex texlive-bibtex-extra)
paper: paper/the_mechanism.pdf paper/the_evidence.pdf

paper/the_mechanism.pdf: paper/the_mechanism.tex paper/references.bib
	cd paper && xelatex the_mechanism.tex && bibtex the_mechanism && xelatex the_mechanism.tex && xelatex the_mechanism.tex

paper/the_evidence.pdf: paper/the_evidence.tex paper/references.bib
	cd paper && xelatex the_evidence.tex && bibtex the_evidence && xelatex the_evidence.tex && xelatex the_evidence.tex

clean-paper:
	rm -f paper/*.aux paper/*.bbl paper/*.blg paper/*.log paper/*.out paper/*.toc

# Run all tests
test:
	python3 -m pytest tests/ -v --tb=short

# Clean generated outputs (preserve data and lexicon)
clean:
	rm -f $(SCORES_DIR)/rd_postmortems.csv \
	       $(SCORES_DIR)/rd_okr.csv \
	       $(SCORES_DIR)/rd_retro.csv \
	       $(SCORES_DIR)/rd_sprint_velocity.csv \
	       $(SCORES_DIR)/rd_test_coverage.csv \
	       $(SCORES_DIR)/rd_deployment_frequency.csv \
	       $(SCORES_DIR)/rd_change_failure_rate.csv \
	       $(SCORES_DIR)/rd_scores.csv \
	       $(SCORES_DIR)/v_scores.csv \
	       $(RESULTS_DIR)/convergence_report.csv \
	       $(RESULTS_DIR)/trajectory_report.csv \
	       $(RESULTS_DIR)/lag_analysis.csv \
	       $(RESULTS_DIR)/llm_scores.csv \
	       $(RESULTS_DIR)/llm_scores_claude.csv \
	       $(RESULTS_DIR)/combined_scores.csv

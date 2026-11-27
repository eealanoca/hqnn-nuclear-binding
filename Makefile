# Run from the project root with the quantum_computing Conda environment active.
PYTHON ?= python
BUILD := $(abspath .build)
FIG := figures/spectral
PLOTS := architecture model_comparison spectral_effect splits splits_column temporal_errors
FIGURES := $(addprefix $(FIG)/,$(addsuffix .pdf,$(PLOTS)))
PAPERS := paper/paper_en.pdf paper/preprint_en.pdf
TEXFLAGS := -interaction=nonstopmode -halt-on-error -file-line-error

.PHONY: help fetch-data verify-data verify-results partitions analyze train figures papers reproduce
help:
	@printf '%s\n' \
	  'make fetch-data      Download missing AME inputs and verify both checksums.' \
	  'make verify-data     Check local AME inputs without network access.' \
	  'make verify-results  Check the stored numerical outputs against the release manifest.' \
	  'make partitions      Reconstruct and check the seven train/validation/test partitions.' \
	  'make analyze         Recompute partner sensitivity, numeric LaTeX tables and plot data.' \
	  'make train           Refit the published models (overwrites saved fit outputs).' \
	  'make -B figures      Rebuild all six English vector figures.' \
	  'make -B papers       Rebuild the six figures and both English manuscripts.' \
	  'make reproduce       Fetch inputs, refit, analyze, check hashes, and rebuild the manuscripts.'

fetch-data:
	$(PYTHON) -B src/fetch_mass_tables.py

verify-data:
	sha256sum -c checksums/inputs.sha256

verify-results:
	sha256sum -c checksums/results.sha256

partitions: verify-data
	$(PYTHON) -B src/export_partitions.py

analyze: partitions
	$(PYTHON) -B src/separation_sensitivity.py
	$(PYTHON) -B src/plot_spectral_study.py

train: verify-data
	OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1 $(PYTHON) -B src/spectral_study.py

figures: $(FIGURES)

$(FIG)/splits_column.pdf: FIGURE_NAME := splits
$(FIG)/splits_column.pdf: COLUMN := \def\SpectralPreviewWidth{251pt}\def\SpectralPartitionColumn{1}
$(FIGURES): $(FIG)/%.pdf: $(wildcard $(FIG)/latex/*.tex) $(wildcard $(FIG)/data/*.dat)
	@mkdir -p "$(BUILD)/figures"
	cd $(FIG) && pdflatex $(TEXFLAGS) -jobname="$*" -output-directory="$(BUILD)/figures" \
	  '$(COLUMN)\def\SpectralPreviewName{$(if $(FIGURE_NAME),$(FIGURE_NAME),$*)}\input{latex/preview}'
	cp "$(BUILD)/figures/$*.pdf" "$@"

papers: $(PAPERS)

paper/preprint_en.pdf: paper/review_notice.tex paper/appendix_en.tex
$(PAPERS): paper/%.pdf: paper/%.tex paper/body_en.tex paper/preamble.tex paper/spectral_results.tex paper/references.bib $(FIGURES)
	@mkdir -p "$(BUILD)/$*"
	cd paper && latexmk -pdf $(TEXFLAGS) -outdir="$(BUILD)/$*" "$*.tex"
	cp "$(BUILD)/$*/$*.pdf" "$@"

reproduce: fetch-data
	$(MAKE) train
	$(MAKE) analyze
	$(MAKE) verify-results
	$(MAKE) -B papers

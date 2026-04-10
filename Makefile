.PHONY: all pdf clean view help

# Report compilation Makefile
# Usage: make [target]

all: pdf

# Full compilation with bibliography
pdf:
	@echo "=== Compiling LaTeX report with bibliography ==="
	pdflatex -interaction=nonstopmode -synctex=1 project_report.tex
	@echo ""
	@echo "=== Running bibliography processing ==="
	bibtex project_report
	@echo ""
	@echo "=== Final compilation passes ==="
	pdflatex -interaction=nonstopmode -synctex=1 project_report.tex
	pdflatex -interaction=nonstopmode -synctex=1 project_report.tex
	@echo ""
	@echo "✓ Report compiled successfully: project_report.pdf"

# Quick compilation without bibliography
quick:
	@echo "=== Quick compilation (without bibliography) ==="
	pdflatex -interaction=nonstopmode project_report.tex
	@echo "✓ Quick compile complete: project_report.pdf"

# View the compiled PDF
view:
	@if [ -f project_report.pdf ]; then \
		echo "Opening project_report.pdf..."; \
		xdg-open project_report.pdf 2>/dev/null || open project_report.pdf 2>/dev/null || start project_report.pdf 2>/dev/null; \
	else \
		echo "Error: project_report.pdf not found. Run 'make pdf' first."; \
		exit 1; \
	fi

# Clean temporary files
clean:
	@echo "=== Cleaning temporary LaTeX files ==="
	rm -f project_report.aux
	rm -f project_report.log
	rm -f project_report.toc
	rm -f project_report.lof
	rm -f project_report.lot
	rm -f project_report.out
	rm -f project_report.bbl
	rm -f project_report.blg
	rm -f project_report.synctex.gz
	rm -f *~
	@echo "✓ Temporary files cleaned"

# Remove PDF (aggressive clean)
distclean: clean
	@echo "=== Removing compiled PDF ==="
	rm -f project_report.pdf
	@echo "✓ Project report removed"

# Show help
help:
	@echo ""
	@echo "Academic Project Report - Compilation Makefile"
	@echo "=============================================="
	@echo ""
	@echo "Available targets:"
	@echo ""
	@echo "  make              - Compile report with bibliography (default)"
	@echo "  make pdf          - Full compilation with bibliography"
	@echo "  make quick        - Quick compilation without bibliography"
	@echo "  make view         - View compiled PDF (requires PDF viewer)"
	@echo "  make clean        - Remove temporary LaTeX files"
	@echo "  make distclean    - Remove all generated files including PDF"
	@echo "  make help         - Show this help message"
	@echo ""
	@echo "Examples:"
	@echo ""
	@echo "  make               # Compile report"
	@echo "  make view          # Compile and open PDF"
	@echo "  make clean         # Clean temporary files"
	@echo ""

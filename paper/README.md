# Conference Paper Workspace (`paper/`)

Springer LNCS conference paper for **Hoá's Midnight Escape** (**14–16 pages total** including References; due **Saturday, 19 December 2026, 12:00 AM**).

Full team plan & writing checklist: [`../docs/plans/CONFERENCE_PAPER_PLAN.md`](../docs/plans/CONFERENCE_PAPER_PLAN.md).

---

## 1. Quick Commands (macOS / Linux)

Run from the `paper/` directory (`cd paper`):

### Compile Full Paper (LaTeX + BibTeX)
```bash
pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
```

### Quick Recompile (when only editing `.tex` text, no new citations)
```bash
pdflatex -interaction=nonstopmode main.tex
```

### Open the Compiled PDF
```bash
# macOS
open main.pdf

# Windows (PowerShell)
start main.pdf

# Linux
xdg-open main.pdf
```

### One-Liner: Full Compile + Open PDF (macOS)
```bash
pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex && open main.pdf
```

### Check Page Count & Missing Citations / References
```bash
# Check exact page count
grep "Output written on main.pdf" main.log

# Check for undefined references or citations (should print nothing)
grep -iE "undefined|warning.*reference|warning.*citation" main.log
```

### Clean Temporary Build Files (before committing or zipping)
```bash
rm -f main.aux main.bbl main.blg main.log main.out main.toc
```

> **Note for macOS BasicTeX users:** If `pdflatex` is not found in your terminal, add TeX Live to your `PATH` first:
> ```bash
> export PATH="/Library/TeX/texbin:$PATH"
> ```
> Required packages beyond BasicTeX: `algorithms`, `algorithmicx`, `vntex` (`sudo tlmgr install algorithms algorithmicx vntex`).  
> Alternatively, you can upload the `paper/` folder directly to **Overleaf** (Compiler: `pdfLaTeX`).

---

## 2. File Ownership (Edit Only Your Assigned Files)

| Member | Files to Edit | Target Budget |
| :--- | :--- | :---: |
| **Tran Ninh Nhat Minh** | `main.tex`, `sections/01_introduction.tex`, `sections/03a_environment_astar.tex`, `sections/05_discussion.tex` (§5.3) | ~3.4 p + LaTeX Lead |
| **Ninh Hoang Quan** | `sections/02_related_work.tex`, `sections/03b_discretization_agents.tex`, `references.bib` | ~3.4 p + BibTeX Lead |
| **Nguyen Vu Minh Khoi** | `sections/03c_rewards_training.tex`, `sections/05_discussion.tex` (§§5.1–5.2), `sections/06_conclusion.tex` | ~2.7 p |
| **Nguyen Duy Khanh** | `sections/00_abstract.tex`, `sections/04_results.tex`, `sections/05_discussion.tex` (§5.3), `figures/` | ~4.1 p |

---

## 3. Git Workflow (`paper_v1` Branch)

```bash
# 1. Pull latest paper_v1 before editing
git checkout paper_v1
git pull origin paper_v1

# 2. Edit your assigned section(s), compile & verify 0 errors, then clean temp files
rm -f paper/main.aux paper/main.bbl paper/main.blg paper/main.log paper/main.out

# 3. Commit and push only your changed files
git add paper/sections/<your_file>.tex
git commit -m "Draft <section name>"
git push origin paper_v1
```

---

## 4. Packaging Final Moodle Submission (PDF + LaTeX ZIP)

When the paper is finalized at **14–16 pages** with 0 errors/warnings:

```bash
cd paper
pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex

# Copy final PDF
cp main.pdf ../Scientific_Paper_LNCS.pdf

# Create clean LaTeX source ZIP (excluding temporary build artifacts)
cd ..
zip -r Scientific_Paper_LaTeX.zip paper/ \
  -x "paper/*.aux" "paper/*.bbl" "paper/*.blg" "paper/*.log" "paper/*.out" "paper/*.toc" "paper/.DS_Store" "paper/*/.DS_Store"

ls -lh Scientific_Paper_LNCS.pdf Scientific_Paper_LaTeX.zip
```

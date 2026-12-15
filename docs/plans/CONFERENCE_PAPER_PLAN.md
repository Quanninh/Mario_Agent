# Conference Paper Writing & Task Distribution Plan (Springer LNCS, 14–16 Pages)

**Target Deliverable:** Professional Conference Paper (PDF + ZIP of complete LaTeX project)  
**Template:** Official Springer LNCS (`llncs.cls` + `splncs04.bst`)  
**Page Limit:** **14–16 pages total** (including References; **aim for 15 pages**)  
**Deadline:** **Saturday, 19 December 2026, 12:00 AM** (Internal freeze: **Friday, 18 December 2026, 8:00 PM**)  
**Source Material:** 50-page course project report (`report_v3:springer_lncs/`) + *Guideline for Scientific Writing* (University of Graz, Nov 2025)

---

## 1. Core Shift: 50-Page Course Report → 15-Page Conference Paper

A conference paper is **not** a compressed software manual. To meet publication standards and fit 14–16 pages cleanly, we restructure the report along three strict rules:

| Action | Content from the 50-Page Report | Rationale |
| :--- | :--- | :--- |
| **REMOVE completely** | • Section 4 (*Teamwork & Project Management*)<br>• Section 6 (*Implementation Details*: UML diagrams, entity dataclasses, Pygame renderer/sprites, God Mode, code listings, tech stack)<br>• Non-academic web citations (Pinterest, travel blogs, news articles)<br>• Course metadata (Student IDs, "Course: Games and AI", "Instructor: ...") | Conference papers evaluate **scientific contribution**, not university team logistics or GUI engineering. Removing these immediately saves ~24 pages. |
| **CONDENSE & FORMALIZE** | • Section 1 + Section 3 → **1. Introduction** (with explicit Research Questions RQ1–RQ3)<br>• Section 2 → **2. Related Work** (tight, gap-driven literature synthesis)<br>• Section 5 + core env/A\* specs from Section 6 → **3. Methodology**<br>• Section 8 → **6. Conclusion and Future Work** (no new citations) | Keeps every mathematical definition, invariant, algorithm, and baseline reproducible while eliminating repetition. |
| **SPLIT & SHARPEN** | • Section 7 (*Experimental Results & Evaluation*) → split into:<br>&nbsp;&nbsp;– **4. Experimental Results** (strictly factual, neutral reporting)<br>&nbsp;&nbsp;– **5. Discussion** (interpretation against RQs & literature, limitations) | Directly satisfies *Guideline for Scientific Writing* Sections 3.6–3.7 and standard LNCS conference structure. |

---

## 2. Paper Structure & Strict Page Budget (Target: 15.0 Pages)

> **Title Rule (Guideline §3.1):** Clear, meaningful, **no acronyms** in the title or section headings.  
> **Suggested Title:** *Curriculum-Driven Evaluation of Tabular Q-Learning and Hybrid Expected SARSA in Procedurally Generated Two-Dimensional Platformers*

| Section | LaTeX File (`paper/sections/`) | Target Pages | Content Scope & Key Visuals | Primary Owner |
| :--- | :--- | :---: | :--- | :--- |
| **Title, Authors, Abstract & Keywords** | `00_abstract.tex` + `main.tex` | **0.5 p** | LNCS header (VGU affiliation), **150–200 word** structured Abstract (Problem → Objective → Methods → Core Results → Conclusion), 4–5 Keywords. | **Nguyen Duy Khanh** (Abstract) + **Minh** (Header) |
| **1. Introduction** | `01_introduction.tex` | **1.5 p** | Broad RL/platformer context → relevance & knowledge gap → explicit **RQ1–RQ3** & bulleted contributions → brief paper roadmap. | **Tran Ninh Nhat Minh** |
| **2. Related Work** | `02_related_work.tex` | **1.5 p** | Concise review of (i) Tabular & Expected TD methods, (ii) Hybrid Off-/On-Policy RL, (iii) Reward Shaping & Curriculum Learning, (iv) Platformer Benchmarks & Search Baselines. Every paragraph justifies our gap. | **Ninh Hoang Quan** |
| **3. Methodology** | | **4.4 p** | *(4 compact subsections — max 3 heading levels)* | |
| &nbsp;&nbsp;3.1 Benchmark Environment & Search Baseline | `03a_environment_astar.tex` | 1.5 p | MDP tuple, 6-action space, 8-level progression (**Table 1**: compact level/hazard matrix), procedural `LevelGenerator`, Weighted A\* solvability oracle (`w = 1.5`). **Fig. 1**: compact environment/hazard overview. | **Tran Ninh Nhat Minh** |
| &nbsp;&nbsp;3.2 Egocentric State Discretization | `03b_discretization_agents.tex` | 0.8 p | Formal 15-tuple state space (`8,847,360` discrete states), spatial-invariance justification, sparse hash-table storage & uniform tie-breaking. | **Ninh Hoang Quan** |
| &nbsp;&nbsp;3.3 Learning Algorithms & Hybrid Targets | `03b_discretization_agents.tex` | 1.1 p | Tabular Q-Learning vs. Hybrid Expected Q-SARSA (Expected, Linear $\beta$-blending, Hazard-Gated switching) + **Algorithm 1** (unified update loop). | **Ninh Hoang Quan** |
| &nbsp;&nbsp;3.4 Reward Shaping & Training Protocol | `03c_rewards_training.tex` | 1.0 p | Sparse, Dense, Balanced reward equations + Curriculum vs. Separate training ($\epsilon$-rewarming, map-seed rotation, path replay). | **Nguyen Vu Minh Khoi** |
| **4. Experimental Results** | `04_results.tex` | **3.3 p** | **Factual & neutral only** (no interpretation yet). **Table 2**: hyperparameters & protocol. Select only **4–5 highest-signal figures** + **2–3 summary tables** covering: (a) Reward & Curriculum vs. Separate, (b) Tabular Q vs. Hybrid variants, (c) 100-seed blind generalization vs. Weighted A\*, (d) statistical significance tests. | **Nguyen Duy Khanh** |
| **5. Discussion** | `05_discussion.tex` | **1.5 p** | (5.1–5.2) Direct answers to **RQ1–RQ3** & interpretation relative to cited literature; (5.3) Failure-mode analysis, A\* vs. RL trade-offs & critical limitations. | **Khoi** (5.1–5.2) + **Minh & Khanh** (5.3) |
| **6. Conclusion and Future Work** | `06_conclusion.tex` | **0.7 p** | Concise synthesis of methods, findings, and practical impact + concrete future research directions. **Strict rule: NO new topics, NO citations.** | **Nguyen Vu Minh Khoi** |
| **References** | `references.bib` | **1.2 p** | **16–22 peer-reviewed/scholarly references** in Springer LNCS `splncs04` style with DOIs/ISBNs. Zero uncited entries; drop blog/Pinterest links. | **Ninh Hoang Quan** (Lead) + all |
| **TOTAL** | | **~14.6–15.0 p** | **Strictly within 14–16 pages** (1-page safety margin). | **Minh** (Final page-budget & build check) |

---

## 3. Team Task Distribution (Same Subsystem Ownership)

Each member works on dedicated `.tex` files inside `paper/sections/` to prevent merge conflicts:

### Member 1 — Tran Ninh Nhat Minh (`10423077`) — ~3.4 pages + LaTeX Lead
- **Role:** Introduction, Environment & Search Author + **LaTeX Integrator & Release Manager**
- **Owned Files:**
  - `paper/main.tex` (LNCS template setup, `llncs`, clean author block, standard `\linespread{1.0}`)
  - `paper/sections/01_introduction.tex` (**Full Section 1**: motivation, research gap, RQ1–RQ3, contributions, paper outlook)
  - `paper/sections/03a_environment_astar.tex` (**Section 3.1**: MDP, 8-level summary table, procedural generator, Weighted A\* oracle, Fig. 1)
  - `paper/sections/05_discussion.tex` (**Co-author, §5.3**: A\* vs. RL trade-offs and simulation/discretization limitations)
- **Integration Duties:** Enforce the **14–16 page** limit, fix float placement/overfull boxes, verify 0 LaTeX/BibTeX warnings, and assemble the final **PDF + LaTeX ZIP** submission package.

### Member 2 — Ninh Hoang Quan (`10423097`) — ~3.4 pages + Bibliography Lead
- **Role:** Literature, State Abstraction & Algorithms Author + **Bibliography Manager**
- **Owned Files:**
  - `paper/sections/02_related_work.tex` (**Section 2**: State of the Art / Related Work)
  - `paper/sections/03b_discretization_agents.tex` (**Sections 3.2 & 3.3**: 15-tuple State Discretization, Tabular Q-Learning, Hybrid Expected Q-SARSA variants, **Algorithm 1**)
  - `paper/references.bib` (Audit every citation: keep peer-reviewed sources only, add missing DOIs/ISBNs, ensure 100% cited-in-text consistency)

### Member 3 — Nguyen Vu Minh Khoi (`10423144`) — ~2.7 pages + Consistency Reviewer
- **Role:** Rewards/Training, Discussion Synthesis & Conclusion Author
- **Owned Files:**
  - `paper/sections/03c_rewards_training.tex` (**Section 3.4**: Sparse/Dense/Balanced reward formulation, Curriculum vs. Separate protocol, $\epsilon$-rewarming & seed rotation)
  - `paper/sections/05_discussion.tex` (**Co-author, §§5.1–5.2**: direct answers to RQ1–RQ3 and interpretation against cited literature)
  - `paper/sections/06_conclusion.tex` (**Section 6**: Conclusion & Future Work — strictly concise, **zero new citations**)

### Member 4 — Nguyen Duy Khanh (`10423056`) — ~4.1 pages (heavy on existing plots/tables)
- **Role:** Abstract, Experimental Results & Failure-Mode Analysis Author
- **Owned Files:**
  - `paper/sections/00_abstract.tex` (**Abstract** ≤ 200 words + **Keywords**)
  - `paper/sections/04_results.tex` (**Section 4**: Setup + strictly neutral, factual Experimental Results with curated **4–5 figures** and **2–3 tables**)
  - `paper/sections/05_discussion.tex` (**Co-author, §5.3**: empirical failure-mode interpretation)

---

## 4. Scientific Writing & Compliance Checklist (University of Graz Guideline + Springer LNCS)

Every team member **must verify** their assigned `.tex` file against this checklist before opening a Pull Request:

- [ ] **Template & Formatting (LNCS):** Standard `llncs` class, `splncs04` BibTeX style, **no** separate cover page, **no** Table of Contents, **no** List of Figures/Tables. Do not hack margins or shrink fonts artificially.
- [ ] **Title & Headings:** No acronyms in the paper title or section headings; maximum 3 heading levels (`\section`, `\subsection`, `\subsubsection`); never place two headings back-to-back without introductory text between them.
- [ ] **Academic Tone & Style (Guideline §4.2):**
  - Short, precise, unambiguous sentences; objective third-person voice (avoid `"I"` / colloquialisms / jokes).
  - Use **present tense** for currently valid factual statements and equations.
  - Eliminate subjective filler adjectives (*"very"*, *"important"*, *"interesting"*, *"special"*, *"amazing"*).
  - Define every non-standard abbreviation on first use (e.g., *Markov Decision Process (MDP)*, *Reinforcement Learning (RL)*).
- [ ] **Citation Rigor (Guideline §2):**
  - Attach citations to **specific sentences**, never dump one citation at the end of a long paragraph.
  - Every entry in `references.bib` must be cited in text, and every `\cite{}` must exist in `references.bib`.
  - Include DOIs/ISBNs wherever available; use only scholarly/peer-reviewed sources (plus official software references if needed).
- [ ] **Results vs. Discussion Separation (Guideline §§3.6–3.7):**
  - **Section 4 (Results)** states numbers, trends, and statistical test outcomes neutrally **without** judging or comparing to prior papers.
  - **Section 5 (Discussion)** interprets *why* results occurred, ties back to **RQ1–RQ3** and cited literature, and reflects critically on limitations.
- [ ] **Conclusion Discipline (Guideline §3.8):** No new ideas, no new metrics, and **no citations** in Section 6.
- [ ] **Figures & Tables (Guideline §4.4):**
  - Table captions **above** tables; figure captions **below** figures.
  - Never write *"as shown in the table below"* — always use explicit cross-references (`Table~\ref{...}`, `Fig.~\ref{...}`).
  - Every figure and table must be thoroughly described in prose so the main findings are understandable from the text alone.
  - Keep total count tight (**~5–6 figures** and **~3–4 tables** across the whole paper) at high resolution (vector PDF/PNG ≥ 300 DPI).

---

## 5. Git Workflow & Modular Folder Setup

Keep the 50-page report (`springer_lncs/`) untouched and create a clean, standalone `paper/` directory on a dedicated branch:

```text
paper/
├── llncs.cls
├── splncs04.bst
├── main.tex
├── references.bib
├── figures/              # Only the 5–6 curated high-res figures used in the paper
└── sections/
    ├── 00_abstract.tex
    ├── 01_introduction.tex
    ├── 02_related_work.tex
    ├── 03a_environment_astar.tex
    ├── 03b_discretization_agents.tex
    ├── 03c_rewards_training.tex
    ├── 04_results.tex
    ├── 05_discussion.tex
    └── 06_conclusion.tex
```

**Branching Rule:**
1. Minh creates branch `paper_v1` with the `paper/` scaffold and pushes it to GitHub.
2. Each member creates a short-lived branch from `paper_v1` (e.g., `paper/quan-related-methods`, `paper/khoi-rewards-conclusion`, `paper/khanh-results-discussion`) and edits **only their assigned `.tex` files**.
3. Never commit compiled junk (`main.aux`, `main.log`, `main.blg`, `main.out`) while drafting; only include clean source files + final compiled `main.pdf` at release.

---

## 6. 3-Day Execution Schedule (Dec 15 → Dec 18, 2026)

| Day | Milestone | Deliverables |
| :--- | :--- | :--- |
| **Day 1 — Tue, Dec 15** | **Scaffold & Condensation** | • Minh sets up `paper/` scaffold on `paper_v1` + drafts Section 3.1.<br>• Khoi defines final **RQ1–RQ3** (shared on Discord immediately so everyone aligns!).<br>• Quan drafts Section 2 + Sections 3.2–3.3 and cleans `references.bib`.<br>• Khanh selects the exact **4–5 figures** and **2–3 tables** for Section 4. |
| **Day 2 — Wed, Dec 16** | **Full Draft Complete** | • All 4 members push complete drafts of Sections 1–6 + Abstract to `paper_v1`.<br>• Minh compiles full draft and reports exact page count per section. |
| **Day 3 — Thu, Dec 17** | **Tightening & Peer Review** | • Trim or expand sections to hit **15.0 pages** (strictly within 14–16 pages).<br>• Cross-review every section against the **Section 4 Compliance Checklist** (numbers synced across Abstract, Results, Discussion, Conclusion; 0 `[?]`; no citations in Conclusion; no acronyms in headings). |
| **Day 4 — Fri, Dec 18 (by 8:00 PM)** | **Final Build & Submission** | • Final `pdflatex → bibtex → pdflatex → pdflatex` build (0 errors, 0 warnings).<br>• Export **2 Moodle files**: `Scientific_Paper.pdf` (14–16 pages) + `Scientific_Paper_LaTeX.zip` (clean `paper/` folder with `.tex`, `.bib`, `llncs.cls`, `splncs04.bst`, `figures/`, excluding `.aux/.log/.blg`).<br>• Upload to Moodle before **Sat, Dec 19, 12:00 AM**. |

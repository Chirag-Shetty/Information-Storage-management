# Submission notes (book chapter)

Deliverable: `docs/chapter/Chapter_ContextAware_Tiering.docx` (about 12,000 words of body text, 6 figures, 9 tables, 25 references, key terms, appendix).
Source: `docs/chapter/*.md`; rebuild with `python scripts/build_chapter.py`.

## Before sending
1. Fill author names, affiliations and e-mail in `docs/chapter/authors.txt`, rebuild.
2. Verify every reference (volume/pages were written from memory; check each against the publisher's page).
3. Read the whole text once and put it into your own voice; publishers run similarity checks and some screen for machine-written text.
4. Confirm the call is still open and read its length/format rules (IGI "Expanding the Value Proposition of Applied AI": proposal 31 Dec 2026, full chapter 15 Apr 2027, >= 10,000 words per the call text I could see; check the page).
5. Journal alternative if the teacher accepts it: MDPI Applied Sciences special issue on data-aware/predictive storage.

## What the study honestly shows (so the abstract matches the results)
* Beats LRU/LFU/FIFO by 59-66% on held-out synthetic scenarios; 8% faster than a fixed type rule.
* RL ties a gated forecast (PredGreedy); classifier gives no measurable job-time benefit; zero-shot transfer to real traces fails.
* Real traces: mixed (best average on VMware, 3-5% behind gated heuristics on Twitter, behind Static/LRU on the PyTorch job).

## Superseded material
`archive_v1/` holds the first-iteration models and results (byte-ratio state encoding). `docs/RESULTS.md` describes that first iteration; the current numbers are in `results/tables/` and the chapter.

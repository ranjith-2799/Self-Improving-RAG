# Corpus — Document Foundation (Phase 0)

This folder holds the three real-world document corpora that power the RAG
pipeline, plus the hand-labeled evaluation question set.

> **Why real data matters:** the #1 reason portfolio RAG projects look weak is
> toy data. These corpora are what make the demo credible.

## Structure

```
corpus/
├── README.md                     ← you are here
├── ground_truth_questions.csv    ← 50 hand-labeled eval questions (Phase 2)
├── corpus_a_banking/             ← 20–30 banking-compliance PDFs (PRIMARY)
├── corpus_b_medical/             ← 10–15 medical-guideline PDFs
└── corpus_c_technical/           ← Python / FastAPI documentation
```

## Git policy

The actual document files (`.pdf`, `.docx`, `.txt`, `.html`, `.zip`) are
**git-ignored** — they are large and may carry licensing constraints. What
*does* get committed:

- This folder structure (via the per-corpus `README.md` files)
- The per-corpus `README.md` notes
- `ground_truth_questions.csv`

So teammates can see the structure and questions, then supply their own PDFs.

## Rules of thumb

- **Use text-based PDFs, not scanned images.** If you can select/highlight the
  text in the PDF, PyMuPDF can read it. Scanned image PDFs need OCR — skip them.
- **Keep it modest.** Supabase free tier = 500 MB. ~60 normal PDFs is fine.
- **Record the source/licence** of each document (see each corpus README).

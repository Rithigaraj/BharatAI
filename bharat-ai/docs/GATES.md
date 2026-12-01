# Gates - what to run, what to send back

| Part | Run | Pass condition | Send me |
|---|---|---|---|
| 4 | `cd backend; python -m pytest -q`, then in the app: chat 6+ turns, close and reopen the app, continue | Tests pass; history survives restart | Failing test output; 20-30 test conversations with notes on wrong-language replies; the `check`/`retried` info from `GET /conversations/{id}` |
| 5A | `python scripts\make_sample_pdfs.py`, add them (and your 10 to 15 real PDFs) in Knowledge base | Old-font pages flagged; scanned pages OCR'd; no garbage text indexed | Screenshot or text of the per-page table for each PDF (click the file name), plus any PDF that failed |
| 5B | `python scripts\make_gold_template.py --n 160` (add `--draft` to let the model propose questions), write ~150 questions with correct pages, save as `eval\datasets\gold.tsv`; add ~20 unanswerable rows (`answerable` = 0) | `python eval\rag_eval.py --gold eval\datasets\gold.tsv --embed-models hash-ngram,bge-m3 --calibrate` shows Recall@5 >= 0.80 | `eval\reports\rag_*.md` |
| 5C | `python eval\rag_eval.py --gold ... --answers --sample 50` (slow: one model call per question), then rate the CSV by hand | Faithful and correctly cited answers; unanswerable questions get the not-found message | `eval\reports\answers_*.csv` with the RATE columns filled |
| 6A | `scripts\start_app.ps1`: add a PDF, ask, click the source numbers, switch language and script, delete a chat | Whole flow works with Wi-Fi off | Usability notes, screenshots of anything odd |
| 6B | `scripts\build_backend.ps1`, then `scripts\build_installer.ps1 -Models "qwen2.5:3b,bge-m3"`; install on a second machine / clean user; `scripts\verify_offline.ps1 -WithModel` with the network off | Smoke test passes offline; manual checklist ticked | Output of the verify script; `%APPDATA%\Bharat AI\*.log` if it fails to start |
| 7 | `python eval\ab_compare.py --gold <roman questions>` | A feature stays only if it wins by ~5 points | The table |

Language labels (Verified / Beta / Experimental) still come only from `run_eval.py` plus native-rater scores.

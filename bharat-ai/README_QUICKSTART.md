# Bharat AI - quick start (Windows, offline document Q&A)

1. Install Python 3.10+ and Ollama (https://ollama.com/download).
2. Double-click `START_BHARAT_AI.bat`. First run downloads `qwen2.5:3b` (~2 GB) and `bge-m3` (~1.2 GB); after that it works offline.
3. In the browser: click **+ Add document** (PDF, DOCX, PPTX, TXT, MD), wait until it is read, then ask in any language.

Rules built in: answers come ONLY from your documents, with page citations. If the document does not say it, you get
"I could not find this in your documents" (in your language). With no document uploaded, it asks you to upload one.

Scanned PDFs: install Tesseract (UB-Mannheim build) and tick Tamil/Hindi/etc. language data.
Slow on your laptop? Settings tab: lower "Passages sent to the model" to 3, or "Max reply length" to 350.
Check the setup: open http://127.0.0.1:8000/health

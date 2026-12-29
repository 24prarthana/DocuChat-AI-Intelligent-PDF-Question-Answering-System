# DocuChat AI — PDF RAG Assistant

A local Retrieval-Augmented Generation application that extracts text from PDFs, chunks it, embeds it with Sentence Transformers, stores vectors in ChromaDB, retrieves relevant passages, and optionally generates grounded answers through an OpenAI-compatible LLM API.

## RAG pipeline
PDF upload → text extraction → chunking with overlap → Sentence Transformers embeddings → ChromaDB → semantic retrieval → LLM answer with source labels.

## Run locally
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```
The embedding model downloads on first run and requires internet access. Add a valid LLM provider configuration to `.env` for generated answers. Without it, the app displays retrieved excerpts.

## Test
1. Upload two or more public text-based PDFs.
2. Build the knowledge base.
3. Ask a question whose answer is clearly in one PDF.
4. Check whether the retrieved source and page are relevant.
5. Ask an out-of-scope question and verify that the configured LLM says the documents do not contain the answer.

## Limitations
- Scanned/image-only PDFs need OCR; this version extracts selectable PDF text.
- Similarity distance is not itself a relevance score.
- Source labels are based on retrieved chunks; manually verify citations.
- Do not upload confidential, personal or patient data.
- This is a portfolio prototype, not a production-secure knowledge system.

## Resume description (only after you have run and tested it)
"Built DocuChat AI, a PDF-based RAG application using Sentence Transformers and ChromaDB, implementing document chunking, semantic retrieval, and context-grounded LLM responses with source references."

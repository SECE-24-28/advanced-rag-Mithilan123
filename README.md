# SECE Chatbot

A RAG-based chatbot that scrapes [Sri Eshwar College of Engineering](https://sece.ac.in/) and answers questions about it using Groq LLM.

## Project Structure

```
sece scrap/
├── app.py              # Flask backend with RAG pipeline
├── scraper.py          # Website scraper (requests + BeautifulSoup)
├── templates/
│   └── index.html      # Chat UI
├── requirements.txt
└── README.md
```

## How It Works

1. `scraper.py` fetches the homepage and key sub-pages of sece.ac.in
2. Scraped text is chunked and indexed using FAISS + sentence-transformers
3. User questions trigger a hybrid search (semantic + BM25 keyword)
4. Retrieved context is sent to Groq (Llama 3.3) to generate an answer

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API key

Add your Groq API key to the `.env` file in the parent directory:

```
GROQ_API_KEY=your-groq-api-key-here
```

Get your key from [Groq Console](https://console.groq.com/).

### 3. Run

```bash
python app.py
```

Open [http://127.0.0.1:5001](http://127.0.0.1:5001) in your browser.

## Notes

- On first run, the app auto-scrapes sece.ac.in and builds the FAISS index
- Subsequent runs reuse the saved `sece.index` and `sece.chunks` files
- To re-scrape, delete `sece.index`, `sece.chunks`, and `sece_content.txt`

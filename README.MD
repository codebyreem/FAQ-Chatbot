# FAQ Chatbot

A browser-based FAQ Chatbot that matches user questions to the closest predefined answer using natural language processing (NLP) techniques and a clean chat interface.

## Features
- **Text Preprocessing:** Lowercasing, punctuation removal, tokenization, stop-word filtering, and basic word stemming.
- **Similarity Matching:** TF-IDF vectorization paired with cosine similarity scoring and a confidence threshold fallback.
- **Interactive Chat UI:** Responsive chat window with quick-reply suggestion pills and match confidence indicators.
- **Zero-Backend Deployment:** Runs entirely in the browser and is ready for GitHub Pages.

## Tech Stack
- **Frontend:** HTML5, CSS3, Vanilla JavaScript
- **NLP Logic:** Custom tokenizer, stop-word filter, stemmer, TF-IDF vectorizer, and cosine similarity calculator

## How to Run Locally
1. Clone or download this repository.
2. Open `index.html` in any modern web browser (or run via VS Code Live Server).
3. Type a question in the input bar or click one of the suggested topic pills.
## Support FAQ Assistant

An NLP-powered FAQ chatbot built with Python, NLTK, scikit-learn, and Streamlit for fast, accurate customer support retrieval.
It preprocesses natural language input, matches user questions against a structured knowledge base using hybrid similarity scoring, 
and delivers instant, accurate responses through an interactive chat interface.

### Key Features

- **Smart NLP Preprocessing**: Lowercases, cleans punctuation, tokenizes, removes stopwords, and lemmatizes text using NLTK.
- **Hybrid Similarity Matching**: Combines word n-grams (1–2) and character n-grams (3–5) with TF-IDF and cosine similarity to handle paraphrases and minor typos.
- **Multi-Pattern Knowledge Base**: Supports alternative phrasing patterns and categories inside faqs.json without changing application code.
- **Graceful Fallback UX**: Displays confidence scores, matched FAQs, and clickable "Try:" suggestions when a query falls below the threshold.
- **Interactive Chat UI**: Built with Streamlit featuring starter question buttons, chat history, and a sidebar summary.

### Tech Stack

**Language**: Python

**NLP & ML**: NLTK, scikit-learn (TfidfVectorizer, cosine_similarity)

**Frontend**: Streamlit

**Deployment**: Render



## Conclusion

The **Support FAQ Assistant** demonstrates a complete, end-to-end NLP retrieval pipeline—from text preprocessing with **NLTK** and hybrid TF-IDF 
cosine similarity matching with **scikit-learn**, to an interactive **Streamlit** interface deployed live on **Render**. By combining multi-pattern
indexing with confidence-based fallback suggestions, it delivers accurate, user-friendly support responses without relying on heavy infrastructure or external APIs.

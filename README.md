# RAG Assistant Template

A production-ready Retrieval-Augmented Generation (RAG) system built with LangChain, supporting multiple LLM providers (OpenAI, Groq, Google Gemini) and ChromaDB for vector storage.

## 🚀 Features

- **Multi-LLM Support**: OpenAI GPT, Groq Llama, Google Gemini
- **Vector Search**: ChromaDB with HuggingFace embeddings
- **Smart Text Chunking**: LangChain's RecursiveCharacterTextSplitter
- **Document Loading**: Supports multiple text formats
- **Easy Configuration**: Environment-based API key management
- **Persistent Storage**: ChromaDB for vector storage

## 🛠️ Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/rag-assistant-template.git
cd rag-assistant-template
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set up environment variables
Copy `.env.example` to `.env` and add your API keys:

```env
# Choose one or more LLM providers
GROQ_API_KEY=your_groq_api_key_here
GOOGLE_API_KEY=your_google_api_key_here
# OPENAI_API_KEY=your_openai_api_key_here

# Optional configurations
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHROMA_COLLECTION_NAME=rag_documents
```

### 4. Add your documents
Place your `.txt` files in the `data/` directory.

### 5. Run the assistant
```bash
python src/app.py
```

## 📁 Project Structure

```
rag-assistant-template/
├── src/
│   ├── app.py              # Main RAG assistant
│   ├── vectordb.py         # Vector database wrapper
│   └── .env                # Environment variables
├── data/                   # Your documents go here
│   ├── quantum_computing.txt
│   ├── artificial_intelligence.txt
│   └── ...
├── chroma_db/              # Vector database storage
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## 🔧 Configuration

### LLM Providers
The system automatically selects the first available LLM based on API keys:

1. **OpenAI** - GPT models (paid)
2. **Groq** - Llama models (free tier available)
3. **Google Gemini** - Gemini models (generous free tier)

### Getting API Keys

#### Groq (Free)
1. Visit [console.groq.com](https://console.groq.com/)
2. Sign up and generate an API key

#### Google Gemini (Free)
1. Go to [Google AI Studio](https://aistudio.google.com/)
2. Create an API key

#### OpenAI (Paid)
1. Visit [platform.openai.com](https://platform.openai.com/)
2. Add payment method and generate API key

## 💡 Usage Examples

```python
# Initialize the assistant
assistant = RAGAssistant()

# Add documents
documents = load_documents()
assistant.add_documents(documents)

# Ask questions
response = assistant.invoke("What is quantum computing?")
print(response)
```

## 🔍 Sample Queries

Try these questions with the included sample documents:

- "What is quantum computing?"
- "Explain quantum superposition"
- "What are current quantum hardware limitations?"
- "How does artificial intelligence work?"

## 📦 Dependencies

- `langchain-core` - Core LangChain functionality
- `langchain-groq` - Groq LLM integration
- `langchain-google-genai` - Google Gemini integration
- `langchain-text-splitters` - Text chunking
- `chromadb` - Vector database
- `sentence-transformers` - Embeddings
- `python-dotenv` - Environment management

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🚀 Deployment

### Local Development
```bash
python src/app.py
```

### Production Deployment
- Set up environment variables on your hosting platform
- Ensure `chroma_db/` directory is persistent
- Consider using containerization (Docker)

## 📈 Roadmap

- [ ] Support for PDF documents
- [ ] Web interface (Streamlit/Gradio)
- [ ] Conversation history
- [ ] Advanced chunking strategies
- [ ] Performance metrics
- [ ] Docker containerization

## 🐛 Troubleshooting

### Common Issues

1. **Import Error**: Install missing packages with `pip install -r requirements.txt`
2. **API Key Error**: Ensure valid API keys in `.env` file
3. **No Documents Found**: Check that `.txt` files exist in `data/` directory

### Need Help?

- Check the [Issues](https://github.com/yourusername/rag-assistant-template/issues) page
- Create a new issue with details about your problem

---

Made with ❤️ using LangChain and ChromaDB

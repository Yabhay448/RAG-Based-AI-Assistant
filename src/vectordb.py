import os
import chromadb
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

class VectorDB:
    """
    A simple vector database wrapper using ChromaDB with HuggingFace embeddings.
    """

    def __init__(self, collection_name: str = None, embedding_model: str = None):
        """
        Initialize the vector database.

        Args:
            collection_name: Name of the ChromaDB collection
            embedding_model: HuggingFace model name for embeddings
        """
        self.collection_name = collection_name or os.getenv(
            "CHROMA_COLLECTION_NAME", "rag_documents"
        )
        self.embedding_model_name = embedding_model or os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path="./chroma_db")

        # Load embedding model
        print(f"Loading embedding model: {self.embedding_model_name}")
        self.embedding_model = SentenceTransformer(self.embedding_model_name)

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "RAG document collection"},
        )

        print(f"Vector database initialized with collection: {self.collection_name}")

    def chunk_text(self, text: str, chunk_size: int = 500) -> List[str]:
        """
        Simple text chunking by splitting on spaces and grouping into chunks.

        Args:
            text: Input text to chunk
            chunk_size: Approximate number of characters per chunk

        Returns:
            List of text chunks
        """
        
        # OPTION 1: Simple word-based splitting
        #   - Split text by spaces and group words into chunks of ~chunk_size characters
        #   - Keep track of current chunk length and start new chunks when needed

        # implmentation option 1
        # chunks = []
        # words = text.split()
        # current_chunk = []
        # current_length = 0

        # for word in words:
        #     if current_length + len(word) + 1 > chunk_size and current_chunk:
        #         chunks.append(" ".join(current_chunk))
        #         current_chunk = []
        #         current_length = 0
            
        #     current_chunk.append(word)
        #     current_length += len(word) + 1

        # if current_chunk:
        #     chunks.append(" ".join(current_chunk))

    
        # OPTION 2: Use LangChain's RecursiveCharacterTextSplitter
        #   - from langchain_text_splitters import RecursiveCharacterTextSplitter
        #   - Automatically handles sentence boundaries and preserves context better

        # implmentation option 2
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=50,  # Small overlap to preserve context
            length_function=len,
            separators=["\n\n", "\n", ".", "!", "?", " ", ""]
        )
        chunks = text_splitter.split_text(text)
        #
        # OPTION 3: Semantic splitting (advanced)
        #   - Split by sentences using nltk or spacy
        #   - Group semantically related sentences together
        #   - Consider paragraph boundaries and document structure
        #
        # Feel free to try different approaches and see what works best!

        return chunks


    def add_documents(self, documents: List) -> None:
        """
        Add documents to the vector database.

        Args:
            documents: List of documents
        """

        print(f"Processing {len(documents)} documents...")
        
        all_chunks = []
        all_metadatas = []
        all_ids = []
        
        for doc_idx, document in enumerate(documents):
            # Handle both string documents and dict documents
            if isinstance(document, str):
                content = document
                metadata = {"doc_id": doc_idx, "type": "text"}
            elif isinstance(document, dict):
                content = document.get("content", str(document))
                metadata = document.get("metadata", {"doc_id": doc_idx})
                metadata["doc_id"] = doc_idx  # Ensure doc_id exists
            else:
                content = str(document)
                metadata = {"doc_id": doc_idx, "type": "unknown"}
            
            # Chunk the document
            chunks = self.chunk_text(content)
            
            # Create chunk metadata and IDs
            for chunk_idx, chunk in enumerate(chunks):
                chunk_id = f"doc_{doc_idx}_chunk_{chunk_idx}"
                chunk_metadata = metadata.copy()
                chunk_metadata["chunk_id"] = chunk_idx
                
                all_chunks.append(chunk)
                all_metadatas.append(chunk_metadata)
                all_ids.append(chunk_id)
        
        if all_chunks:
            # Create embeddings for all chunks
            print(f"Creating embeddings for {len(all_chunks)} chunks...")
            embeddings = self.embedding_model.encode(all_chunks)
            
            # Add to ChromaDB collection
            self.collection.add(
                documents=all_chunks,
                metadatas=all_metadatas,
                ids=all_ids,
                embeddings=embeddings.tolist()
            )
            
            print(f"Documents added to vector database: {len(all_chunks)} chunks")
        else:
            print("No valid documents found to add")

    def search(self, query: str, n_results: int = 5) -> Dict[str, Any]:
        """
        Search for similar documents in the vector database.

        Args:
            query: Search query
            n_results: Number of results to return

        Returns:
            Dictionary containing search results with keys: 'documents', 'metadatas', 'distances', 'ids'
        """
    

        # Create query embedding
        query_embedding = self.embedding_model.encode([query])
        
        # Search in ChromaDB
        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=n_results
        )
        
        # Extract documents from results
        if results and results["documents"] and results["documents"][0]:
            return results["documents"][0]  # Return the document texts
        else:
            return []

"""Retrieval pipeline for Flat RAG and GraphRAG"""
import logging
from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from src.config import (
    OPENAI_API_KEY, OPENAI_MODEL_NAME, 
    TOP_K_CHUNKS, BFS_MAX_DEPTH
)
from src.database import Neo4jDatabase
from src.gemini_embeddings import GeminiEmbeddings

logger = logging.getLogger(__name__)


class Retriever:
    """Handles both Flat RAG and GraphRAG retrieval"""
    
    def __init__(self, db: Neo4jDatabase):
        """Initialize retriever with database connection"""
        self.db = db
        self.embeddings = GeminiEmbeddings()  # Use Gemini instead of OpenAI
        self.llm = ChatOpenAI(
            openai_api_key=OPENAI_API_KEY,
            model=OPENAI_MODEL_NAME
            # Note: gpt-5-nano only supports temperature=1 (default)
        )
        logger.info("Retriever initialized with Gemini Embeddings and GPT-5-nano")
    
    def retrieve_flat_rag(self, query: str) -> str:
        """Retrieve context using Flat RAG (vector search on chunks)"""
        # Generate query embedding
        query_embedding = self.embeddings.embed_query(query)
        
        # Search for similar chunks
        chunks = self.db.vector_search_chunks(query_embedding, top_k=TOP_K_CHUNKS)
        
        # Combine chunks into context
        if not chunks:
            return "No relevant information found."
        
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(f"[Chunk {i} from {chunk['source']}]:\n{chunk['text']}")
        
        context = "\n\n".join(context_parts)
        return context
    
    def retrieve_graph_rag(self, query: str) -> str:
        """Retrieve context using GraphRAG (BFS traversal from seed nodes)"""
        # Generate query embedding
        query_embedding = self.embeddings.embed_query(query)
        
        # Find seed nodes (entities related to query)
        seed_nodes = self.db.vector_search_entities(query_embedding, top_k=3)
        
        if not seed_nodes:
            return "No relevant entities found in the knowledge graph."
        
        logger.info(f"Seed nodes found: {seed_nodes}")
        
        # Perform BFS traversal
        subgraph_text = self.db.bfs_traversal(seed_nodes, max_depth=BFS_MAX_DEPTH)
        
        # Format context
        context = f"Relevant entities: {', '.join(seed_nodes)}\n\n"
        context += "Knowledge Graph Relationships:\n"
        context += subgraph_text
        
        return context
    
    def generate_answer(self, query: str, context: str, method: str) -> str:
        """Generate answer using LLM with retrieved context"""
        answer_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful AI assistant that answers questions based on the provided context.

Instructions:
- Answer the question using ONLY the information from the context
- Be precise and concise
- If the context doesn't contain enough information, say "I don't have enough information to answer this question"
- Do not make up information
- For questions about people, organizations, or events, cite specific facts from the context
"""),
            ("user", """Context:
{context}

Question: {query}

Answer:""")
        ])
        
        chain = answer_prompt | self.llm
        response = chain.invoke({"context": context, "query": query})
        
        return response.content.strip()
    
    def query_flat_rag(self, query: str) -> Dict[str, Any]:
        """Complete Flat RAG pipeline: retrieve + generate"""
        logger.info(f"Flat RAG Query: {query}")
        
        # Retrieve context
        context = self.retrieve_flat_rag(query)
        
        # Generate answer
        answer = self.generate_answer(query, context, "Flat RAG")
        
        return {
            "method": "Flat RAG",
            "query": query,
            "context": context,
            "answer": answer
        }
    
    def query_graph_rag(self, query: str) -> Dict[str, Any]:
        """Complete GraphRAG pipeline: retrieve + generate"""
        logger.info(f"GraphRAG Query: {query}")
        
        # Retrieve context
        context = self.retrieve_graph_rag(query)
        
        # Generate answer
        answer = self.generate_answer(query, context, "GraphRAG")
        
        return {
            "method": "GraphRAG",
            "query": query,
            "context": context,
            "answer": answer
        }

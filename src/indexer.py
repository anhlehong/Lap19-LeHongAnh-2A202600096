"""Indexing pipeline for Flat RAG and GraphRAG"""
import os
import logging
from typing import List, Dict, Any, Tuple
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from src.config import (
    CHUNK_SIZE, CHUNK_OVERLAP, DATA_DIR,
    OPENAI_API_KEY, OPENAI_MODEL_NAME
)
from src.database import Neo4jDatabase
from src.gemini_embeddings import GeminiEmbeddings
import json
import re

logger = logging.getLogger(__name__)


class Indexer:
    """Handles both Flat RAG and GraphRAG indexing"""

    def __init__(self, db: Neo4jDatabase):
        """Initialize indexer with database connection"""
        self.db = db
        self.embeddings = GeminiEmbeddings()  # Use Gemini instead of OpenAI
        self.llm = ChatOpenAI(
            openai_api_key=OPENAI_API_KEY,
            model=OPENAI_MODEL_NAME
            # Note: gpt-5-nano only supports temperature=1 (default)
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len
        )
        logger.info("Indexer initialized with Gemini Embeddings and GPT-5-nano")

    def load_documents(self) -> List[Tuple[str, str]]:
        """Load all text documents from data directory"""
        documents = []
        for filename in os.listdir(DATA_DIR):
            if filename.endswith('.txt'):
                filepath = os.path.join(DATA_DIR, filename)
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                    documents.append((filename, content))
                    logger.info(f"Loaded document: {filename}")
        return documents

    def index_flat_rag(self, documents: List[Tuple[str, str]]):
        """Index documents for Flat RAG (chunking + embeddings)"""
        logger.info("Starting Flat RAG indexing...")
        chunk_count = 0

        for filename, content in documents:
            # Split document into chunks
            chunks = self.text_splitter.split_text(content)

            # Batch generate embeddings
            embeddings = self.embeddings.embed_documents(chunks)

            for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                # Insert into Neo4j
                chunk_id = f"{filename}_{idx}"
                metadata = {
                    "source": filename,
                    "chunk_index": idx
                }
                self.db.insert_document_chunk(
                    chunk_id, chunk, embedding, metadata)
                chunk_count += 1

        # Log embedding stats
        stats = self.embeddings.get_stats()
        logger.info(
            f"Flat RAG indexing completed: {chunk_count} chunks indexed")
        logger.info(
            f"Gemini Embedding Stats: {stats['model']} - {stats['requests']} requests")

    def _parse_llm_response(self, response_content: str) -> Dict[str, Any]:
        """Parse LLM response to JSON"""
        try:
            content = response_content
            json_match = re.search(
                r'```(?:json)?\s*(\{.*?\})\s*```', content, re.DOTALL)
            if json_match:
                content = json_match.group(1)
            return json.loads(content)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM response: {e}")
            logger.debug(f"Content was: {response_content}")
            return {"entities": [], "relations": []}

    def index_graph_rag(self, documents: List[Tuple[str, str]]):
        """Index documents for GraphRAG (entity extraction + graph building)"""
        logger.info("Starting GraphRAG indexing (Concurrent processing)...")

        all_chunks = []
        # Pre-process all chunks
        for filename, content in documents:
            max_chunk_size = 2000  # characters
            if len(content) > max_chunk_size:
                chunks = []
                current_chunk = ""
                for sentence in content.split('. '):
                    if len(current_chunk) + len(sentence) < max_chunk_size:
                        current_chunk += sentence + '. '
                    else:
                        if current_chunk:
                            chunks.append(current_chunk.strip())
                        current_chunk = sentence + '. '
                if current_chunk:
                    chunks.append(current_chunk.strip())
                logger.info(f"  [{filename}] Split into {len(chunks)} chunks")
                for chunk in chunks:
                    all_chunks.append({"filename": filename, "text": chunk})
            else:
                all_chunks.append({"filename": filename, "text": content})

        logger.info(
            f"Sending {len(all_chunks)} concurrent requests to OpenAI...")

        # 1. BATCH EXTRACT ENTITIES AND RELATIONS
        extraction_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert at extracting structured information from text.
Extract entities (people, organizations, products, locations, dates, events) and their relationships.

Return a JSON object with this structure:
{{
  "entities": [
    {{"name": "Entity Name", "type": "PERSON|ORGANIZATION|PRODUCT|LOCATION|DATE|EVENT"}}
  ],
  "relations": [
    {{"subject": "Entity1", "predicate": "relationship_type", "object": "Entity2"}}
  ]
}}

Important:
- Extract ALL important entities and relationships
- Use clear, consistent entity names
- Relationship types should be verbs or clear predicates (e.g., "FOUNDED", "INVESTED_IN")
- Be precise with dates and temporal relationships
"""),
            ("user",
             "Extract entities and relations from this text:\n\n{text}")
        ])

        chain = extraction_prompt | self.llm

        # This will concurrently send requests using ThreadPoolExecutor under the hood!
        # Set max_concurrency to 50 for fast API execution.
        inputs = [{"text": c["text"]} for c in all_chunks]
        responses = chain.batch(inputs, config={"max_concurrency": 50})

        # 2. AGGREGATE RESULTS
        all_valid_entities = {}  # use dict to deduplicate by name
        all_relations = []

        for response in responses:
            extracted = self._parse_llm_response(response.content)

            # Deduplicate entities
            for e in extracted.get("entities", []):
                name = e.get("name", "")
                if name:
                    # Update type if not exist, favor specific types over UNKNOWN
                    existing_type = all_valid_entities.get(name, "UNKNOWN")
                    new_type = e.get("type", "UNKNOWN")
                    if new_type != "UNKNOWN" or existing_type == "UNKNOWN":
                        all_valid_entities[name] = new_type

            # Collect relations
            for r in extracted.get("relations", []):
                if r.get("subject") and r.get("predicate") and r.get("object"):
                    all_relations.append(r)

        total_entities = len(all_valid_entities)
        total_relations = len(all_relations)

        # 3. BATCH EMBED ALL ENTITIES
        logger.info(f"Batch embedding {total_entities} unique entities...")
        entity_names = list(all_valid_entities.keys())
        # The embed_documents handles its own internal Gemini batching/rate-limiting
        embeddings = self.embeddings.embed_documents(entity_names)

        # 4. BATCH INSERT INTO NEO4J
        logger.info("Inserting entities to Neo4j...")
        for name, embedding in zip(entity_names, embeddings):
            self.db.insert_entity(name, all_valid_entities[name], embedding)

        logger.info("Inserting relationships to Neo4j...")
        for r in all_relations:
            self.db.insert_relationship(
                r["subject"], r["predicate"], r["object"])

        # Log embedding stats
        stats = self.embeddings.get_stats()
        logger.info(
            f"GraphRAG indexing completed: {total_entities} unique entities, {total_relations} relations")
        logger.info(
            f"Gemini Embedding Stats: {stats['model']} - {stats['requests']} requests")

    def run_full_indexing(self):
        """Run complete indexing pipeline for both Flat RAG and GraphRAG"""
        logger.info("=" * 60)
        logger.info("Starting full indexing pipeline")
        logger.info("=" * 60)

        # Clear existing data
        self.db.clear_database()

        # Create vector indexes
        self.db.create_vector_index()

        # Load documents
        documents = self.load_documents()
        logger.info(f"Loaded {len(documents)} documents")

        # Index for Flat RAG
        self.index_flat_rag(documents)

        # Index for GraphRAG
        self.index_graph_rag(documents)

        # Try to print statistics if supported
        try:
            stats = self.db.get_statistics()
            logger.info("=" * 60)
            logger.info("Indexing Statistics:")
            logger.info(f"  Document Chunks: {stats.get('chunks', 0)}")
            logger.info(f"  Entities: {stats.get('entities', 0)}")
            logger.info(f"  Relations: {stats.get('relations', 0)}")
            logger.info("=" * 60)
        except AttributeError:
                     pass

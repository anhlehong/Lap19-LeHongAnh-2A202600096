"""Neo4j database connection and initialization"""
from neo4j import GraphDatabase
from typing import List, Dict, Any
import logging
from src.config import NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, EMBEDDING_DIMENSION

logger = logging.getLogger(__name__)


class Neo4jDatabase:
    """Neo4j database handler"""
    
    def __init__(self):
        """Initialize Neo4j connection"""
        self.driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
        )
        logger.info(f"Connected to Neo4j at {NEO4J_URI}")
    
    def close(self):
        """Close the database connection"""
        if self.driver:
            self.driver.close()
            logger.info("Neo4j connection closed")
    
    def clear_database(self):
        """Clear all nodes and relationships"""
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
            logger.info("Database cleared")
    
    def create_vector_index(self):
        """Create vector index for document chunks and entities"""
        with self.driver.session() as session:
            # Drop existing indexes if they exist
            try:
                session.run("DROP INDEX documentChunkVectorIndex IF EXISTS")
                session.run("DROP INDEX entityVectorIndex IF EXISTS")
            except Exception as e:
                logger.warning(f"Error dropping indexes: {e}")
            
            # Create vector index for DocumentChunk nodes
            session.run("""
                CREATE VECTOR INDEX documentChunkVectorIndex IF NOT EXISTS
                FOR (c:DocumentChunk)
                ON c.embedding
                OPTIONS {indexConfig: {
                    `vector.dimensions`: $dimension,
                    `vector.similarity_function`: 'cosine'
                }}
            """, dimension=EMBEDDING_DIMENSION)
            
            # Create vector index for Entity nodes
            session.run("""
                CREATE VECTOR INDEX entityVectorIndex IF NOT EXISTS
                FOR (e:Entity)
                ON e.embedding
                OPTIONS {indexConfig: {
                    `vector.dimensions`: $dimension,
                    `vector.similarity_function`: 'cosine'
                }}
            """, dimension=EMBEDDING_DIMENSION)
            
            logger.info("Vector indexes created")
    
    def insert_document_chunk(self, chunk_id: str, text: str, embedding: List[float], metadata: Dict[str, Any]):
        """Insert a document chunk with embedding"""
        with self.driver.session() as session:
            session.run("""
                CREATE (c:DocumentChunk {
                    id: $chunk_id,
                    text: $text,
                    embedding: $embedding,
                    source: $source,
                    chunk_index: $chunk_index
                })
            """, chunk_id=chunk_id, text=text, embedding=embedding, 
                source=metadata.get("source", ""), chunk_index=metadata.get("chunk_index", 0))
    
    def insert_entity(self, entity_name: str, entity_type: str, embedding: List[float]):
        """Insert or merge an entity node with embedding"""
        with self.driver.session() as session:
            session.run("""
                MERGE (e:Entity {name: $name})
                SET e.type = $type, e.embedding = $embedding
            """, name=entity_name, type=entity_type, embedding=embedding)
    
    def insert_relationship(self, subject: str, predicate: str, object_entity: str):
        """Insert a relationship between two entities"""
        with self.driver.session() as session:
            session.run("""
                MERGE (s:Entity {name: $subject})
                MERGE (o:Entity {name: $object})
                MERGE (s)-[r:RELATION {type: $predicate}]->(o)
            """, subject=subject, predicate=predicate, object=object_entity)
    
    def vector_search_chunks(self, query_embedding: List[float], top_k: int = 4) -> List[Dict[str, Any]]:
        """Search for similar document chunks using vector similarity"""
        with self.driver.session() as session:
            result = session.run("""
                CALL db.index.vector.queryNodes('documentChunkVectorIndex', $top_k, $query_embedding)
                YIELD node, score
                RETURN node.text AS text, node.source AS source, score
                ORDER BY score DESC
            """, query_embedding=query_embedding, top_k=top_k)
            
            return [{"text": record["text"], "source": record["source"], "score": record["score"]} 
                    for record in result]
    
    def vector_search_entities(self, query_embedding: List[float], top_k: int = 3) -> List[str]:
        """Search for similar entities (seed nodes) using vector similarity"""
        with self.driver.session() as session:
            result = session.run("""
                CALL db.index.vector.queryNodes('entityVectorIndex', $top_k, $query_embedding)
                YIELD node, score
                RETURN node.name AS name
            """, query_embedding=query_embedding, top_k=top_k)
            
            return [record["name"] for record in result]
    
    def bfs_traversal(self, seed_nodes: List[str], max_depth: int = 2) -> str:
        """Perform BFS traversal from seed nodes and return subgraph as text"""
        with self.driver.session() as session:
            result = session.run("""
                MATCH path = (start:Entity)-[r:RELATION*1..$max_depth]-(connected:Entity)
                WHERE start.name IN $seed_nodes
                WITH start, r, connected, path
                UNWIND r AS rel
                RETURN DISTINCT 
                    startNode(rel).name AS subject,
                    rel.type AS predicate,
                    endNode(rel).name AS object
                LIMIT 100
            """, seed_nodes=seed_nodes, max_depth=max_depth)
            
            triples = []
            for record in result:
                triple = f"{record['subject']} -> {record['predicate']} -> {record['object']}"
                triples.append(triple)
            
            if not triples:
                return "No connected entities found in the knowledge graph."
            
            return "\n".join(triples)
    
    def get_statistics(self) -> Dict[str, int]:
        """Get database statistics"""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (c:DocumentChunk)
                WITH count(c) AS chunk_count
                MATCH (e:Entity)
                WITH chunk_count, count(e) AS entity_count
                MATCH ()-[r:RELATION]->()
                RETURN chunk_count, entity_count, count(r) AS relation_count
            """)
            
            record = result.single()
            if record:
                return {
                    "chunks": record["chunk_count"],
                    "entities": record["entity_count"],
                    "relations": record["relation_count"]
                }
            return {"chunks": 0, "entities": 0, "relations": 0}

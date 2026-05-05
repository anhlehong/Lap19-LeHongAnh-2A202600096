"""Check if Neo4j is running and accessible"""
import sys
from neo4j import GraphDatabase
from src.config import NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD


def check_neo4j():
    """Check Neo4j connection and status"""
    print("=" * 60)
    print("Checking Neo4j Connection...")
    print("=" * 60)
    print(f"URI: {NEO4J_URI}")
    print(f"Username: {NEO4J_USERNAME}")
    print()
    
    try:
        # Try to connect
        driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
        )
        
        # Verify connection
        with driver.session() as session:
            result = session.run("RETURN 1 AS test")
            record = result.single()
            
            if record and record["test"] == 1:
                print("✅ Neo4j is running and accessible!")
                
                # Get database statistics
                stats_result = session.run("""
                    MATCH (c:DocumentChunk)
                    WITH count(c) AS chunk_count
                    MATCH (e:Entity)
                    WITH chunk_count, count(e) AS entity_count
                    MATCH ()-[r:RELATION]->()
                    RETURN chunk_count, entity_count, count(r) AS relation_count
                """)
                
                stats = stats_result.single()
                if stats:
                    print()
                    print("Database Statistics:")
                    print(f"  - Document Chunks: {stats['chunk_count']}")
                    print(f"  - Entities: {stats['entity_count']}")
                    print(f"  - Relations: {stats['relation_count']}")
                    
                    if stats['chunk_count'] == 0 and stats['entity_count'] == 0:
                        print()
                        print("⚠️  Database is empty. Run 'uv run main.py' to index data.")
                    else:
                        print()
                        print("✅ Database is indexed and ready!")
                else:
                    print()
                    print("⚠️  Database is empty. Run 'uv run main.py' to index data.")
                
                print()
                print("Neo4j Browser: http://localhost:7474")
                print("=" * 60)
                
        driver.close()
        return True
        
    except Exception as e:
        print(f"❌ Failed to connect to Neo4j!")
        print(f"Error: {e}")
        print()
        print("Troubleshooting:")
        print("1. Make sure Docker is running")
        print("2. Start Neo4j: docker-compose up -d")
        print("3. Wait 30 seconds for Neo4j to start")
        print("4. Check logs: docker-compose logs neo4j")
        print("=" * 60)
        return False


if __name__ == "__main__":
    success = check_neo4j()
    sys.exit(0 if success else 1)

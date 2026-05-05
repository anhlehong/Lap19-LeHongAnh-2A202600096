"""Analyze and visualize benchmark results"""
import json
import sys
from pathlib import Path
from typing import List, Dict, Any


def load_latest_results() -> List[Dict[str, Any]]:
    """Load the most recent results file"""
    logs_dir = Path("logs")
    
    if not logs_dir.exists():
        print("❌ logs/ directory not found. Run 'uv run main.py' first.")
        sys.exit(1)
    
    # Find all result files
    result_files = list(logs_dir.glob("results_*.json"))
    
    if not result_files:
        print("❌ No results files found. Run 'uv run main.py' first.")
        sys.exit(1)
    
    # Get the most recent file
    latest_file = max(result_files, key=lambda p: p.stat().st_mtime)
    
    print(f"Loading results from: {latest_file}")
    print()
    
    with open(latest_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def analyze_results(results: List[Dict[str, Any]]):
    """Analyze and display results"""
    print("=" * 100)
    print("BENCHMARK RESULTS ANALYSIS")
    print("=" * 100)
    print()
    
    # Create comparison table
    print(f"{'ID':<4} {'Query Type':<25} {'Flat RAG':<15} {'GraphRAG':<15} {'Winner':<10}")
    print("-" * 100)
    
    flat_wins = 0
    graph_wins = 0
    
    for result in results:
        qid = result['id']
        query_type = result['query_type']
        flat_latency = result['flat_rag']['latency_seconds']
        graph_latency = result['graph_rag']['latency_seconds']
        
        # Determine winner (lower latency)
        if flat_latency < graph_latency:
            winner = "Flat RAG"
            flat_wins += 1
        else:
            winner = "GraphRAG"
            graph_wins += 1
        
        print(f"{qid:<4} {query_type:<25} {flat_latency:<15.3f} {graph_latency:<15.3f} {winner:<10}")
    
    print("-" * 100)
    print()
    
    # Summary statistics
    total_questions = len(results)
    
    flat_total_latency = sum(r['flat_rag']['latency_seconds'] for r in results)
    flat_total_tokens = sum(r['flat_rag']['total_tokens'] for r in results)
    flat_avg_latency = flat_total_latency / total_questions
    flat_avg_tokens = flat_total_tokens / total_questions
    
    graph_total_latency = sum(r['graph_rag']['latency_seconds'] for r in results)
    graph_total_tokens = sum(r['graph_rag']['total_tokens'] for r in results)
    graph_avg_latency = graph_total_latency / total_questions
    graph_avg_tokens = graph_total_tokens / total_questions
    
    print("SUMMARY STATISTICS")
    print("=" * 100)
    print(f"Total Questions: {total_questions}")
    print()
    
    print("FLAT RAG:")
    print(f"  Total Latency:    {flat_total_latency:.3f}s")
    print(f"  Average Latency:  {flat_avg_latency:.3f}s")
    print(f"  Total Tokens:     {flat_total_tokens:,}")
    print(f"  Average Tokens:   {flat_avg_tokens:.1f}")
    print(f"  Wins (Speed):     {flat_wins}")
    print()
    
    print("GRAPHRAG:")
    print(f"  Total Latency:    {graph_total_latency:.3f}s")
    print(f"  Average Latency:  {graph_avg_latency:.3f}s")
    print(f"  Total Tokens:     {graph_total_tokens:,}")
    print(f"  Average Tokens:   {graph_avg_tokens:.1f}")
    print(f"  Wins (Speed):     {graph_wins}")
    print()
    
    print("COMPARISON:")
    latency_diff = graph_avg_latency - flat_avg_latency
    latency_pct = (latency_diff / flat_avg_latency) * 100
    token_diff = graph_avg_tokens - flat_avg_tokens
    token_pct = (token_diff / flat_avg_tokens) * 100
    
    print(f"  Latency Difference:  {latency_diff:+.3f}s ({latency_pct:+.1f}%)")
    print(f"  Token Difference:    {token_diff:+.1f} ({token_pct:+.1f}%)")
    print()
    
    # Query type breakdown
    print("QUERY TYPE BREAKDOWN:")
    print("-" * 100)
    
    query_types = {}
    for result in results:
        qtype = result['query_type']
        if qtype not in query_types:
            query_types[qtype] = {'count': 0, 'flat_latency': 0, 'graph_latency': 0}
        
        query_types[qtype]['count'] += 1
        query_types[qtype]['flat_latency'] += result['flat_rag']['latency_seconds']
        query_types[qtype]['graph_latency'] += result['graph_rag']['latency_seconds']
    
    for qtype, stats in sorted(query_types.items()):
        count = stats['count']
        flat_avg = stats['flat_latency'] / count
        graph_avg = stats['graph_latency'] / count
        print(f"  {qtype:<30} Count: {count:<3} Flat: {flat_avg:.3f}s  Graph: {graph_avg:.3f}s")
    
    print()
    print("=" * 100)
    
    # Sample answers comparison
    print()
    print("SAMPLE ANSWERS COMPARISON")
    print("=" * 100)
    
    # Show first 3 questions
    for i, result in enumerate(results[:3], 1):
        print(f"\n[Question {result['id']}] {result['query']}")
        print(f"Type: {result['query_type']}")
        print(f"Expected: {result['expected_answer']}")
        print()
        print(f"Flat RAG Answer:")
        print(f"  {result['flat_rag']['answer']}")
        print()
        print(f"GraphRAG Answer:")
        print(f"  {result['graph_rag']['answer']}")
        print("-" * 100)


def main():
    """Main analysis function"""
    results = load_latest_results()
    analyze_results(results)
    
    print()
    print("💡 Tips:")
    print("  - Check logs/ directory for detailed logs")
    print("  - Open Neo4j Browser at http://localhost:7474 to visualize the graph")
    print("  - Run 'uv run python test_query.py \"Your question\"' to test custom queries")
    print()


if __name__ == "__main__":
    main()

import argparse
import json
from lib.hybrid_search import HybridSearch
from lib.search_utils import movies
import logging

def main() -> None:
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of results to evaluate (k for precision@k, recall@k)",
    )

    args = parser.parse_args()
    limit = args.limit
    hybrid_search = HybridSearch(movies)
    with open('data/golden_dataset.json') as file:
        golden_dataset = json.load(file)['test_cases']
    
    for test_case in golden_dataset:
        results = hybrid_search.rrf_search(test_case['query'],60,limit)
        retrieved = []
        relevant = []
        for id,data in results:
            if data['document']['title'] in test_case['relevant_docs']:
                relevant.append(data['document']['title'])
            
            retrieved.append(data['document']['title'])
            
        
        precision = len(relevant)/len(results)
        recall = len(relevant)/len(test_case['relevant_docs'])
        if precision+recall==0:
            continue
        
        f1 = (2*precision*recall)/(precision+recall)
        print(f"Query: {test_case['query']}")
        print(f"Precision@{limit}: {round(precision,4):.4f}")
        print(f"Recall@{limit}: {round(recall,4):.4f}")
        print(f"F1 Score: {round(f1,4):.4f}")
        print(f"Retrieved: {', '.join(retrieved)}")
        print(f"Relevant: {', '.join(relevant)}")
    
    





if __name__ == "__main__":
    main()
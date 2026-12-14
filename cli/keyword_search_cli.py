import argparse
import math
from  lib.keyword_search import search,remove_punctuation,InvertedIndex,tokenize_single_term,BM25_K1,BM25_B
invertedIndex = InvertedIndex()

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    build_parser = subparsers.add_parser("build", help="Build and save the inverted index")
    tf_parser = subparsers.add_parser("tf", help="get the term frequency for a term in the specific doc")
    idf_parser = subparsers.add_parser('idf',help="Get the IDF Value for a Term")
    tfidf_parser = subparsers.add_parser('tfidf',help="Compute the TFIDF wrt to a term and a document ")
    bm25_idf_parser = subparsers.add_parser(
    "bm25idf", help="Get BM25 IDF score for a given term"
    )
    bm25_tf_parser = subparsers.add_parser(
    "bm25tf", help="Get BM25 TF score for a given document ID and term"
    )
    bm25search_parser = subparsers.add_parser(
    "bm25search", help="Search movies using full BM25 scoring"
    )
    

    search_parser.add_argument("query", type=str, help="Search query")
    tf_parser.add_argument("doc_id", type=int, help="Document ID")
    tf_parser.add_argument("term", type=str, help="Term to count")
    idf_parser.add_argument("term",type=str,help="Term to find IDF for")
    tfidf_parser.add_argument('doc_id',type=int,help="Document Id")
    tfidf_parser.add_argument('term',type=str,help="Term")
    bm25_idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF score for")
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument(
        "k1", type=float, nargs="?", default=BM25_K1, help="Tunable BM25 K1 parameter"
    )
    bm25_tf_parser.add_argument(
    "b", type=float, nargs="?", default=BM25_B, help="Tunable BM25 b parameter"
)
    bm25search_parser.add_argument("query", type=str, help="Search query")
    
    args = parser.parse_args()

    match args.command:
        case "search":
            print(f"Searching for: {args.query}")
            results = search(args.query,invertedIndex)
            for i in range(0,len(results)):
                print(f"{i+1}. {results[i]['title']}")
        case "build":
            invertedIndex.build_command()
            # print(f"First document for token 'merida' = {invertedIndex.get_documents('merida')[0]}")
        case "tf":
            invertedIndex.load()
            term = tokenize_single_term(args.term)
            print(invertedIndex.get_tf(args.doc_id, term))
        case "idf":
            invertedIndex.load()
            term = tokenize_single_term(args.term)
            idf = math.log((len(invertedIndex.docmap) + 1) / (len(invertedIndex.get_documents(term)) + 1))
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")

        case "tfidf":
            invertedIndex.load()
            term = tokenize_single_term(args.term)
            tf_score = invertedIndex.get_tf(args.doc_id,term)
            idf_score = math.log((len(invertedIndex.docmap) + 1) / (len(invertedIndex.get_documents(term)) + 1))
            tf_idf = tf_score*idf_score
            print(f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}")

        case "bm25idf":
            bm25idf = invertedIndex.bm25_idf_command(args.term)
            print(f"BM25 IDF score of '{args.term}': {bm25idf:.2f}")

        case 'bm25tf':
            bm25tf = invertedIndex.bm25_tf_command(args.doc_id,args.term,args.k1,args.b)
            print(f"BM25 TF score of '{args.term}' in document '{args.doc_id}': {bm25tf:.2f}")

        case 'bm25search':
            invertedIndex.load()
            bm25_search_results = invertedIndex.bm25_search(args.query)
            for i in range(len(bm25_search_results)):
                print(f"{i+1}. ({bm25_search_results[i][1]['id']}) {bm25_search_results[i][1]['title']} - Score: {bm25_search_results[i][0]:.2f}")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
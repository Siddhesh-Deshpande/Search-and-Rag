import argparse
from lib.semantic_search import (
    embed_query_text,
    embed_text,
    semantic_chunk,
    semantic_search,
    verify_embeddings,
    verify_model,
    embed_chunks,
    search_chunked,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    subparsers.add_parser("verify", help="Print semantic search model information")
    subparsers.add_parser("verify-embeddings", help="Print movie embedding information")
    embed_text_parser = subparsers.add_parser(
        "embed-text", help="Print embedding information for a text"
    )
    embed_text_parser.add_argument("text", type=str, help="Text to embed")
    embed_query_parser = subparsers.add_parser(
        "embed-query", help="Print embedding information for a query"
    )
    embed_query_parser.add_argument("query", type=str, help="Query to embed")
    search_parser = subparsers.add_parser(
        "search", help="Search movies using a query"
    )
    search_parser.add_argument("query", type=str, help="Search query")
    search_parser.add_argument(
        "--limit", type=int, default=5, help="Maximum number of results"
    )
    search_chunked_parser = subparsers.add_parser(
        "search-chunked", help="Search movies using chunked descriptions"
    )
    search_chunked_parser.add_argument("query", type=str, help="Search query")
    search_chunked_parser.add_argument(
        "--limit", type=int, default=5, help="Maximum number of results"
    )
    chunk_parser = subparsers.add_parser(
        "chunk", help="Split text into fixed-size chunks"
    )
    chunk_parser.add_argument("text", type=str, help="Text to chunk")
    chunk_parser.add_argument(
        "--chunk-size", type=int, default=200, help="Maximum characters per chunk"
    )
    chunk_parser.add_argument(
            "--overlap", type=int, default=0, help="Maximum characters overlap with previous chunk"
        )
    semantic_chunk_parser = subparsers.add_parser(
        "semantic-chunk", help="Chunk text for semantic search"
    )
    embed_chunks_parser = subparsers.add_parser(
        'embed-chunks',help="Embeddings the Movie Descriptions"
    )

    semantic_chunk_parser.add_argument("text", type=str, help="Text to chunk")
    semantic_chunk_parser.add_argument(
        "--max-chunk-size",
        type=int,
        default=4,
        help="Maximum size of each chunk",
    )
    semantic_chunk_parser.add_argument(
        "--overlap", type=int, default=0, help="Overlap between chunks"
    )
    args = parser.parse_args()

    if args.command == "chunk" and args.chunk_size <= 0:
        parser.error("--chunk-size must be a positive integer")

    match args.command:
        case "verify":
            verify_model()
        case "verify-embeddings":
            verify_embeddings()
        case "embed-text":
            embed_text(args.text)
        case "embed-query":
            embed_query_text(args.query)
        case "search":
            semantic_search(args.query, args.limit)
        case "search-chunked":
            search_chunked(args.query, args.limit)
        case "chunk":
            words = args.text.strip().split(" ")
            chunks = []
            for i in range(0,len(words),args.chunk_size):
                chunks.append(" ".join(words[i:min(i+args.chunk_size,len(words))]))
            print(f"Chunking {len(args.text)} characters")
            for i in range(len(chunks)):
                current_chunk = chunks[i]
                overlap_part = ""
                if i!=0:
                    prev_chunk_words = list(chunks[i-1].split())
                    overlap_part = " ".join(prev_chunk_words[len(prev_chunk_words)-args.overlap:])
                current_chunk  = overlap_part +(" " if (i>0 and args.overlap) else "")+current_chunk
                print(f"{i+1}. {current_chunk}")

        case "semantic-chunk":
            chunks = semantic_chunk(
                args.text, args.max_chunk_size, args.overlap
            )
            print(f"Semantically chunking {len(args.text)} characters")
            for i in range(len(chunks)):
                print(f"{i+1}. {chunks[i]}")
        case "embed-chunks":
            embed_chunks()
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
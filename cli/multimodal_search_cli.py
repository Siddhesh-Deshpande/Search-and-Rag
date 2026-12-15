import argparse
from lib.multimodal_search import verify_image_embedding,image_search_command

def main() -> None:
    parser = argparse.ArgumentParser(description="Multimodal Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    verify_image_embedding_parser = subparsers.add_parser(
        "verify-image-embedding", help="Verify image embedding"
    )
    verify_image_embedding_parser.add_argument(
        "image_path", type=str, help="Path to the image file"
    )
    image_search_search_parser = subparsers.add_parser(
        'image-search',help="Image Search"
    )
    image_search_search_parser.add_argument(
        'image_path',type=str,help="Path to image file"
    )
    args = parser.parse_args()

    match args.command:
        case "verify-image-embedding":
            verify_image_embedding(args.image_path)
        case 'image-search':
            results = image_search_command(args.image_path)
            for i in range(len(results)):
                print(f"{i+1}. {results[i][1]['title']} (similarity: {results[i][0]:.3f})")
                print(results[i][1]['description'])
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()

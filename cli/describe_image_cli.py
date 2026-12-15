from sympy import content
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
import argparse
import mimetypes
import base64
SYSTEM_PROMPT="""Given the included image and text query, rewrite the text query to improve search results from a movie database. Make sure to:
- Synthesize visual and textual information
- Focus on movie-specific details (actors, scenes, style, etc.)
- Return only the rewritten query, without any additional commentary"""

llm = ChatOpenAI(model='gemini-4-hydrogen-low',api_key='123456',base_url='http://127.0.0.1:8317/v1')


def main() -> None:
    parser = argparse.ArgumentParser(description="Describe Image CLI")
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to an image file",
    )
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="Text query to rewrite based on the image",
    )

    args = parser.parse_args()
    mime, _ = mimetypes.guess_type(args.image)
    mime = mime or "image/jpeg"
    with open(args.image,'rb') as file:
        image = file.read()
    
    data_url = f"data:{mime};base64,{base64.b64encode(image).decode()}"

    response = llm.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=[{'type':'text','text':args.query},{'type':'image_url','image_url':{"url": data_url}}])
        ]
    )
    content = response.content
    if content is None:
        raise RuntimeError("No text in API response")
    
    print(f"Rewritten query: {content.strip()}")
    if response.usage_metadata is not None:
        print(f"Total tokens:    {response.usage_metadata.get('total_tokens')}")

    



if __name__ == "__main__":
    main()

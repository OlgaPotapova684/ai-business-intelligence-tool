import argparse
import sys
from typing import List

from core.hf_client import HFClient, HFClientConfig


DEFAULT_CANDIDATE_TAGS: List[str] = [
    "finance",
    "marketing",
    "sales",
    "product",
    "customer support",
    "operations",
    "supply chain",
    "human resources",
    "legal",
    "security",
    "technology",
    "strategy",
    "risk",
    "compliance",
    "economics",
    "healthcare",
    "education",
    "politics",
    "environment",
    "sports",
]


def _read_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _read_text_from_args_or_stdin(text_arg: str | None) -> str:
    if text_arg is not None:
        return text_arg
    return sys.stdin.read()


def main() -> int:
    parser = argparse.ArgumentParser(description="AI Business Intelligence Tool (Hugging Face Inference API)")
    parser.add_argument("--text", help="Input text. If omitted, the program reads from stdin.")
    parser.add_argument("--text-file", help="Path to a text file to analyze (overrides --text and stdin).")
    parser.add_argument(
        "--token-file",
        default="secrets/hf_token.txt",
        help="Path to a file containing your HF token (default: secrets/hf_token.txt).",
    )
    parser.add_argument(
        "--candidate-tags",
        help="Comma-separated candidate tags for zero-shot classification.",
        default=",".join(DEFAULT_CANDIDATE_TAGS),
    )
    parser.add_argument("--top-k", type=int, default=3, help="How many tags to return (default: 3).")
    args = parser.parse_args()

    if args.text_file:
        try:
            text = _read_file(args.text_file)
        except OSError as e:
            print(f"Error: failed to read --text-file: {e}", file=sys.stderr)
            return 2
    else:
        text = _read_text_from_args_or_stdin(args.text)

    text = text.strip()
    if not text:
        print("Error: empty input text. Provide --text, --text-file, or pipe text via stdin.", file=sys.stderr)
        return 2

    candidate_tags = [t.strip() for t in str(args.candidate_tags).split(",") if t.strip()]
    if not candidate_tags:
        print("Error: empty candidate tag list.", file=sys.stderr)
        return 2

    token = None
    if args.token_file:
        try:
            token = HFClient.load_token_from_file(args.token_file)
        except Exception:
            token = None

    client = HFClient(config=HFClientConfig(token=token))
    summary = client.summarize(text)
    sentiment = client.get_sentiment(text)
    top_tags = client.classify_topics(text, candidate_tags, top_k=max(1, int(args.top_k)))

    print("SUMMARY:")
    print(summary)
    print()
    print("SENTIMENT:")
    print(sentiment)
    print()
    print("TAGS:")
    for label, score in top_tags[:3]:
        print(f"- {label} ({score:.4f})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())


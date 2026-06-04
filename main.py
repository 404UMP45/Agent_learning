from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from research_agent.orchestrator import run_research


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the research-writing assistant."
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="Research question. If omitted, the program prompts for one.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Directory where the final report markdown file should be saved.",
    )
    return parser.parse_args()


def save_markdown_report(report: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"research_report_{timestamp}.md"
    output_path.write_text(report, encoding="utf-8")
    return output_path


def main() -> None:
    args = parse_args()

    if args.question:
        question = " ".join(args.question).strip()
    else:
        question = input("Research question: ").strip()

    if not question:
        raise SystemExit("Research question cannot be empty.")

    state = run_research(question)

    if args.out_dir:
        output_path = save_markdown_report(state.final_report, args.out_dir)
        print(f"\nSaved markdown report to: {output_path}")

    print("\n\n================ FINAL REPORT ================\n")
    print(state.final_report)

    print("\n\n================ QUALITY REVIEW ================\n")
    if state.quality_review:
        print(state.quality_review.model_dump_json(indent=2))
    else:
        print("No quality review available.")


if __name__ == "__main__":
    main()

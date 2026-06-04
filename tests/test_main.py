from main import save_markdown_report


def test_save_markdown_report(tmp_path) -> None:
    output_path = save_markdown_report("# Report\n\nBody", tmp_path)

    assert output_path.parent == tmp_path
    assert output_path.suffix == ".md"
    assert output_path.read_text(encoding="utf-8") == "# Report\n\nBody"

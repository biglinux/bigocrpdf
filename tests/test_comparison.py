from bigocrpdf.utils.comparison import compare_pdfs, get_batch_statistics


def test_empty_batch_statistics_have_complete_schema():
    assert get_batch_statistics([]) == {
        "total_files": 0,
        "total_input_size_bytes": 0,
        "total_output_size_bytes": 0,
        "total_input_size_mb": 0.0,
        "total_output_size_mb": 0.0,
        "total_size_change_bytes": 0,
        "total_size_change_mb": 0.0,
        "average_size_change_percent": 0.0,
        "total_pages": 0,
        "total_words": 0,
        "files_larger": 0,
        "files_smaller": 0,
        "files_same_size": 0,
    }


def test_split_output_is_compared_as_a_whole(tmp_path):
    import pikepdf

    paths = []
    for name, pages in (("input.pdf", 3), ("part-1.pdf", 2), ("part-2.pdf", 1)):
        with pikepdf.Pdf.new() as pdf:
            for _page in range(pages):
                pdf.add_blank_page()
            pdf.save(tmp_path / name)
        paths.append(str(tmp_path / name))
    source, *parts = paths

    result = compare_pdfs(source, parts, include_thumbnails=False)

    assert result.output_path == parts[0]
    assert result.output_size_bytes == sum((tmp_path / part).stat().st_size for part in parts)
    assert result.output_pages == 3

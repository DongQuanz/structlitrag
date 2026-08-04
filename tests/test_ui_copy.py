from app.ui.copy import text, validate_copy_catalog


def test_copy_catalogs_have_identical_keys() -> None:
    validate_copy_catalog()


def test_core_product_language_is_spec_aligned() -> None:
    assert text("en", "results.matrix") == "Literature Matrix"
    assert text("en", "results.related_work") == "Related Work"
    assert text("vi", "results.matrix") == "Ma trận tổng quan"
    assert text("vi", "app.name") == "StructLitRAG"

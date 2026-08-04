"""Compact English/Vietnamese copy for the public workspace."""

from __future__ import annotations

from typing import Any

_COPY = {
    "en": {
        "app.name": "StructLitRAG",
        "papers.title": "Find papers",
        "papers.query.placeholder": "Search arXiv by topic",
        "papers.search": "Search",
        "papers.results": "Search results",
        "papers.empty": "Enter a topic to search arXiv.",
        "papers.add": "Add selected",
        "papers.selected": "Selected papers",
        "papers.remove": "Remove",
        "papers.move_up": "Move up",
        "papers.move_down": "Move down",
        "papers.continue": "Continue",
        "papers.minimum": "Select at least 2 papers.",
        "papers.card.abstract_missing": "Abstract unavailable.",
        "papers.search.no_results": "No matching papers were found.",
        "papers.search.unavailable": "arXiv is temporarily unavailable.",
        "papers.search.failed": "Search could not be completed.",
        "papers.search.invalid": "Enter a valid research topic.",
        "papers.action.select": "Select at least one paper first.",
        "papers.action.basket": "Select a paper in the basket first.",
        "configuration.title": "Configure review",
        "configuration.topic": "Main topic or research question",
        "configuration.topic.placeholder": "How do the selected approaches differ?",
        "configuration.dimensions": "Compare by",
        "configuration.selected": "Selected papers",
        "configuration.back": "Back",
        "configuration.generate": "Generate",
        "results.title": "Results",
        "results.matrix": "Literature Matrix",
        "results.related_work": "Related Work",
        "results.references": "References",
        "results.export": "Export",
        "results.export_action": "Export",
        "results.new_review": "New review",
        "results.back": "Back to configuration",
        "results.loading": "Generating your review",
        "results.unavailable_cell": "No grounded evidence was available.",
        "results.disclaimer": "Verify generated content against the cited papers.",
        "results.failed": "The review could not be generated.",
        "results.skipped": "{count} unavailable paper(s) were skipped.",
        "export.matrix_csv": "Matrix — CSV",
        "export.matrix_markdown": "Matrix — Markdown",
        "export.matrix_latex": "Matrix — LaTeX",
        "export.related_work_markdown": "Related Work — Markdown",
        "export.related_work_latex": "Related Work — LaTeX",
        "export.references_bibtex": "References — BibTeX",
        "dimension.problem": "Problem",
        "dimension.method": "Method",
        "dimension.dataset": "Dataset",
        "dimension.results": "Results",
        "dimension.limitations": "Limitations",
    },
    "vi": {
        "app.name": "StructLitRAG",
        "papers.title": "Tìm paper",
        "papers.query.placeholder": "Tìm paper trên arXiv theo chủ đề",
        "papers.search": "Tìm kiếm",
        "papers.results": "Kết quả tìm kiếm",
        "papers.empty": "Nhập chủ đề để tìm trên arXiv.",
        "papers.add": "Thêm paper đã chọn",
        "papers.selected": "Paper đã chọn",
        "papers.remove": "Xóa",
        "papers.move_up": "Lên",
        "papers.move_down": "Xuống",
        "papers.continue": "Tiếp tục",
        "papers.minimum": "Hãy chọn ít nhất 2 paper.",
        "papers.card.abstract_missing": "Không có abstract.",
        "papers.search.no_results": "Không tìm thấy paper phù hợp.",
        "papers.search.unavailable": "arXiv hiện tạm thời không khả dụng.",
        "papers.search.failed": "Không thể hoàn tất tìm kiếm.",
        "papers.search.invalid": "Hãy nhập một chủ đề nghiên cứu hợp lệ.",
        "papers.action.select": "Hãy chọn ít nhất một paper trước.",
        "papers.action.basket": "Hãy chọn một paper trong danh sách trước.",
        "configuration.title": "Cấu hình tổng hợp",
        "configuration.topic": "Chủ đề chính hoặc câu hỏi nghiên cứu",
        "configuration.topic.placeholder": "Các phương pháp được chọn khác nhau như thế nào?",
        "configuration.dimensions": "So sánh theo",
        "configuration.selected": "Paper đã chọn",
        "configuration.back": "Quay lại",
        "configuration.generate": "Tạo kết quả",
        "results.title": "Kết quả",
        "results.matrix": "Ma trận tổng quan",
        "results.related_work": "Related Work",
        "results.references": "Tài liệu tham khảo",
        "results.export": "Xuất tệp",
        "results.export_action": "Xuất tệp",
        "results.new_review": "Tạo mới",
        "results.back": "Quay lại cấu hình",
        "results.loading": "Đang tạo bản tổng hợp",
        "results.unavailable_cell": "Không có bằng chứng được truy hồi đủ tin cậy.",
        "results.disclaimer": "Hãy đối chiếu nội dung được tạo với các paper được trích dẫn.",
        "results.failed": "Không thể tạo bản tổng hợp.",
        "results.skipped": "Đã bỏ qua {count} paper không thể xử lý.",
        "export.matrix_csv": "Ma trận — CSV",
        "export.matrix_markdown": "Ma trận — Markdown",
        "export.matrix_latex": "Ma trận — LaTeX",
        "export.related_work_markdown": "Related Work — Markdown",
        "export.related_work_latex": "Related Work — LaTeX",
        "export.references_bibtex": "Tài liệu tham khảo — BibTeX",
        "dimension.problem": "Vấn đề",
        "dimension.method": "Phương pháp",
        "dimension.dataset": "Dữ liệu",
        "dimension.results": "Kết quả",
        "dimension.limitations": "Hạn chế",
    },
}


def text(locale: str, key: str, **values: Any) -> str:
    if locale not in _COPY:
        raise ValueError("locale is unsupported")
    try:
        template = _COPY[locale][key]
    except KeyError as exc:
        raise KeyError(f"unknown copy key: {key}") from exc
    return template.format(**values)


def validate_copy_catalog() -> None:
    if set(_COPY["en"]) != set(_COPY["vi"]):
        raise ValueError("copy catalogs have different key sets")


validate_copy_catalog()

__all__ = ["text", "validate_copy_catalog"]

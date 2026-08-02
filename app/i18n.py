"""Stable English and Vietnamese copy for the Gradio workspace."""

from __future__ import annotations

from string import Formatter
from types import MappingProxyType
from typing import Any

SUPPORTED_LOCALES = ("en", "vi")

_EN = {
    "app.title": "StructLitRAG",
    "app.subtitle": "Build a literature-review draft through three clear steps.",
    "controls.locale.label": "Language",
    "controls.locale.info": "Change interface language without changing your work.",
    "controls.appearance.label": "Appearance",
    "controls.appearance.info": "Choose the system, light, or dark appearance.",
    "locale.en": "English",
    "locale.vi": "Vietnamese",
    "appearance.system": "System",
    "appearance.light": "Light",
    "appearance.dark": "Dark",
    "step.indicator": "Step {current} of {total} — {name}",
    "pane.papers.name": "Papers",
    "pane.papers.title": "1. Papers",
    "pane.papers.description": "Discover papers deliberately and keep one exact selected-paper basket.",
    "pane.configuration.name": "Review configuration",
    "pane.configuration.title": "2. Review configuration",
    "pane.configuration.description": "Configure the review topic and dimensions here. Configuration operations are not active yet.",
    "pane.review.name": "Review and exports",
    "pane.review.title": "3. Review and exports",
    "pane.review.description": "Generate, read, and export the review here. Generation and exports are not active yet.",
    "nav.back": "Back",
    "nav.next": "Next",
    "papers.source.label": "Paper source",
    "papers.source.fixed": "Fixed corpus",
    "papers.source.arxiv": "arXiv",
    "papers.source.confirm_clear": "Clear the selected basket when changing source",
    "papers.source.apply": "Change source",
    "papers.source.confirm_required": "Confirm that the selected basket may be cleared before changing source.",
    "papers.fixed.info": "Browse the validated fixed-corpus catalog. No index or model work runs here.",
    "papers.search.query.label": "Discovery topic",
    "papers.search.query.placeholder": "For example: retrieval-augmented generation for scientific literature",
    "papers.search.action": "Search arXiv",
    "papers.search.empty": "Submit a discovery topic to search arXiv metadata.",
    "papers.search.invalid": "Enter a valid discovery topic before searching.",
    "papers.search.source_required": "Choose arXiv before submitting a discovery search.",
    "papers.search.status.success": "Search completed. Select papers to add to the basket.",
    "papers.search.status.partial": "Some metadata was unavailable; the displayed papers remain usable.",
    "papers.search.status.no_results": "No matching valid versioned papers were found.",
    "papers.search.status.unavailable": "Search is temporarily unavailable. Submit an explicit search again later.",
    "papers.search.status.failed": "Search could not return safe paper metadata.",
    "papers.discovery.heading": "Discovery results",
    "papers.discovery.empty": "No paper cards are available for this source yet.",
    "papers.card.authors": "Authors",
    "papers.card.year": "Year",
    "papers.card.categories": "Categories",
    "papers.card.categories_unavailable": "Not provided by this catalog",
    "papers.card.abstract_unavailable": "An abstract is not provided by this catalog.",
    "papers.basket.add": "Add selected papers",
    "papers.basket.heading": "Selected-paper basket",
    "papers.basket.empty": "No papers selected yet.",
    "papers.basket.remove": "Remove",
    "papers.basket.move_up": "Move up",
    "papers.basket.move_down": "Move down",
    "papers.basket.choose": "Choose one selected paper first.",
    "papers.basket.add_failed": "The selected papers could not be added from the current retained authority.",
    "papers.basket.not_ready": "{count} selected. Choose at least {minimum} and at most {maximum} papers.",
    "papers.basket.ready": "{count} selected. The paper-count requirement is satisfied (maximum {maximum}).",
    "papers.basket.advance_required": "Select at least two papers before continuing.",
    "papers.runtime.missing": "Retained paper metadata is no longer available. Search again or remove the unavailable selection.",
    "papers.runtime.selected_missing": "Selected paper metadata is unavailable",
}

_VI = {
    "app.title": "StructLitRAG",
    "app.subtitle": "Tạo bản nháp tổng quan tài liệu qua ba bước rõ ràng.",
    "controls.locale.label": "Ngôn ngữ",
    "controls.locale.info": "Đổi ngôn ngữ giao diện mà không làm thay đổi công việc của bạn.",
    "controls.appearance.label": "Giao diện",
    "controls.appearance.info": "Chọn giao diện theo hệ thống, sáng hoặc tối.",
    "locale.en": "Tiếng Anh",
    "locale.vi": "Tiếng Việt",
    "appearance.system": "Hệ thống",
    "appearance.light": "Sáng",
    "appearance.dark": "Tối",
    "step.indicator": "Bước {current} trên {total} — {name}",
    "pane.papers.name": "Bài báo",
    "pane.papers.title": "1. Bài báo",
    "pane.papers.description": "Chủ động khám phá bài báo và giữ một giỏ bài báo đã chọn chính xác.",
    "pane.configuration.name": "Cấu hình tổng quan",
    "pane.configuration.title": "2. Cấu hình tổng quan",
    "pane.configuration.description": "Cấu hình chủ đề và các khía cạnh tổng quan tại đây. Các thao tác cấu hình chưa được kích hoạt.",
    "pane.review.name": "Tổng quan và xuất tệp",
    "pane.review.title": "3. Tổng quan và xuất tệp",
    "pane.review.description": "Tạo, đọc và xuất bản tổng quan tại đây. Chức năng tạo và xuất tệp chưa được kích hoạt.",
    "nav.back": "Quay lại",
    "nav.next": "Tiếp theo",
    "papers.source.label": "Nguồn bài báo",
    "papers.source.fixed": "Kho cố định",
    "papers.source.arxiv": "arXiv",
    "papers.source.confirm_clear": "Xóa giỏ bài báo đã chọn khi đổi nguồn",
    "papers.source.apply": "Đổi nguồn",
    "papers.source.confirm_required": "Hãy xác nhận cho phép xóa giỏ bài báo đã chọn trước khi đổi nguồn.",
    "papers.fixed.info": "Duyệt danh mục kho cố định đã kiểm tra. Không lập chỉ mục hoặc chạy mô hình tại đây.",
    "papers.search.query.label": "Chủ đề khám phá",
    "papers.search.query.placeholder": "Ví dụ: sinh tăng cường truy xuất cho tài liệu khoa học",
    "papers.search.action": "Tìm trên arXiv",
    "papers.search.empty": "Gửi một chủ đề khám phá để tìm siêu dữ liệu arXiv.",
    "papers.search.invalid": "Hãy nhập chủ đề khám phá hợp lệ trước khi tìm.",
    "papers.search.source_required": "Hãy chọn arXiv trước khi gửi truy vấn khám phá.",
    "papers.search.status.success": "Đã tìm xong. Chọn bài báo để thêm vào giỏ.",
    "papers.search.status.partial": "Một phần siêu dữ liệu không sẵn có; các bài đang hiển thị vẫn dùng được.",
    "papers.search.status.no_results": "Không tìm thấy bài báo có phiên bản hợp lệ phù hợp.",
    "papers.search.status.unavailable": "Tìm kiếm tạm thời không sẵn có. Hãy chủ động gửi lại sau.",
    "papers.search.status.failed": "Tìm kiếm không thể trả về siêu dữ liệu bài báo an toàn.",
    "papers.discovery.heading": "Kết quả khám phá",
    "papers.discovery.empty": "Chưa có thẻ bài báo cho nguồn này.",
    "papers.card.authors": "Tác giả",
    "papers.card.year": "Năm",
    "papers.card.categories": "Danh mục",
    "papers.card.categories_unavailable": "Danh mục này không cung cấp",
    "papers.card.abstract_unavailable": "Danh mục này không cung cấp tóm tắt.",
    "papers.basket.add": "Thêm các bài đã chọn",
    "papers.basket.heading": "Giỏ bài báo đã chọn",
    "papers.basket.empty": "Chưa chọn bài báo nào.",
    "papers.basket.remove": "Xóa",
    "papers.basket.move_up": "Chuyển lên",
    "papers.basket.move_down": "Chuyển xuống",
    "papers.basket.choose": "Trước tiên hãy chọn một bài trong giỏ.",
    "papers.basket.add_failed": "Không thể thêm các bài đã chọn từ thẩm quyền đang được giữ lại.",
    "papers.basket.not_ready": "Đã chọn {count}. Hãy chọn ít nhất {minimum} và nhiều nhất {maximum} bài.",
    "papers.basket.ready": "Đã chọn {count}. Số lượng bài đã đạt yêu cầu (tối đa {maximum}).",
    "papers.basket.advance_required": "Hãy chọn ít nhất hai bài báo trước khi tiếp tục.",
    "papers.runtime.missing": "Siêu dữ liệu bài báo được giữ lại không còn sẵn có. Hãy tìm lại hoặc xóa lựa chọn không sẵn có.",
    "papers.runtime.selected_missing": "Siêu dữ liệu bài báo đã chọn không sẵn có",
}

CATALOGS = MappingProxyType(
    {
        "en": MappingProxyType(_EN),
        "vi": MappingProxyType(_VI),
    }
)


def _fields(template: str) -> tuple[str, ...]:
    return tuple(
        field_name for _, field_name, _, _ in Formatter().parse(template) if field_name is not None
    )


def validate_catalogs() -> None:
    """Require identical stable keys, non-empty copy, and matching placeholders."""
    if tuple(CATALOGS) != SUPPORTED_LOCALES:
        raise ValueError("localization catalog order differs from supported locales")
    reference_keys = set(CATALOGS[SUPPORTED_LOCALES[0]])
    if not reference_keys:
        raise ValueError("localization catalogs must not be empty")
    for locale, catalog in CATALOGS.items():
        if set(catalog) != reference_keys:
            raise ValueError(f"localization catalog {locale} has incomplete keys")
        for key, value in catalog.items():
            if (
                not isinstance(key, str)
                or not key
                or not isinstance(value, str)
                or not value.strip()
            ):
                raise ValueError(f"localization catalog {locale} contains an empty entry")
            if _fields(value) != _fields(CATALOGS["en"][key]):
                raise ValueError(f"localization placeholders differ for {key}")


def message(locale: str, key: str, **values: Any) -> str:
    """Resolve one stable message key for a validated locale."""
    if locale not in CATALOGS:
        raise ValueError("unsupported locale")
    if key not in CATALOGS[locale]:
        raise KeyError(key)
    return CATALOGS[locale][key].format(**values)


def locale_choices(locale: str) -> tuple[tuple[str, str], ...]:
    return tuple((message(locale, f"locale.{value}"), value) for value in SUPPORTED_LOCALES)


def appearance_choices(locale: str) -> tuple[tuple[str, str], ...]:
    return tuple(
        (message(locale, f"appearance.{value}"), value) for value in ("system", "light", "dark")
    )


validate_catalogs()

__all__ = [
    "CATALOGS",
    "SUPPORTED_LOCALES",
    "appearance_choices",
    "locale_choices",
    "message",
    "validate_catalogs",
]

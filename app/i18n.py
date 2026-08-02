"""Stable English and Vietnamese copy for the empty Gradio shell."""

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
    "pane.papers.description": "Paper discovery and selection are not active in this shell.",
    "pane.configuration.name": "Review configuration",
    "pane.configuration.title": "2. Review configuration",
    "pane.configuration.description": "Configure the review topic and dimensions here. Configuration operations are not active yet.",
    "pane.review.name": "Review and exports",
    "pane.review.title": "3. Review and exports",
    "pane.review.description": "Generate, read, and export the review here. Generation and exports are not active yet.",
    "nav.back": "Back",
    "nav.next": "Next",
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
    "pane.papers.description": "Chức năng khám phá và chọn bài báo chưa được kích hoạt trong giao diện khung này.",
    "pane.configuration.name": "Cấu hình tổng quan",
    "pane.configuration.title": "2. Cấu hình tổng quan",
    "pane.configuration.description": "Cấu hình chủ đề và các khía cạnh tổng quan tại đây. Các thao tác cấu hình chưa được kích hoạt.",
    "pane.review.name": "Tổng quan và xuất tệp",
    "pane.review.title": "3. Tổng quan và xuất tệp",
    "pane.review.description": "Tạo, đọc và xuất bản tổng quan tại đây. Chức năng tạo và xuất tệp chưa được kích hoạt.",
    "nav.back": "Quay lại",
    "nav.next": "Tiếp theo",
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

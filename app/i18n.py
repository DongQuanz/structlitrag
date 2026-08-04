"""Stable English and Vietnamese copy for the Gradio workspace."""

from __future__ import annotations

from string import Formatter
from types import MappingProxyType
from typing import Any

SUPPORTED_LOCALES = ("en", "vi")

_EN = {
    "app.title": "StructLitRAG",
    "app.subtitle": "Build a literature-review draft through three clear steps.",
    "a11y.skip_to_workspace": "Skip to review workspace",
    "a11y.workspace": "Literature-review workspace",
    "a11y.paper_status": "Paper discovery status",
    "a11y.basket_status": "Selected-paper status",
    "a11y.configuration_status": "Review configuration status",
    "a11y.result_status": "Review generation status",
    "a11y.result_progress": "Review generation progress",
    "a11y.result_warning": "Review quality warning",
    "a11y.downloads": "Review downloads",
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
    "pane.configuration.description": "Set the review question independently from discovery and choose the dimensions to analyze.",
    "pane.review.name": "Review and exports",
    "pane.review.title": "3. Review and exports",
    "pane.review.description": "Generate one review deliberately, read the selected-only result, and download deterministic exports.",
    "nav.back": "Back",
    "nav.next": "Next",
    "nav.start_another": "Start another review",
    "nav.reset_notice": "A new review is ready. Your language and appearance preferences were kept.",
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
    "papers.search.loading": "Searching arXiv metadata. No papers are being downloaded.",
    "papers.search.retry": "Retry arXiv search",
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
    "papers.card.multiple_authors_suffix": " et al.",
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
    "configuration.topic.label": "Main review topic or research question",
    "configuration.topic.placeholder": "For example: How do the selected methods compare?",
    "configuration.topic.info": "Required. Discovery topics are not used automatically.",
    "configuration.dimensions.label": "Review dimensions",
    "configuration.dimensions.info": "Choose at least one dimension. All five are selected by default.",
    "configuration.dimension.problem": "Problem",
    "configuration.dimension.method": "Method",
    "configuration.dimension.dataset": "Dataset",
    "configuration.dimension.results": "Results",
    "configuration.dimension.limitations": "Limitations",
    "configuration.basket.heading": "Selected papers (read only)",
    "configuration.return_to_papers": "Return to Papers",
    "configuration.validation.papers": "Return to Papers and select at least two papers before continuing.",
    "configuration.validation.runtime": "Some selected-paper details are unavailable. Return to Papers to restore or remove them.",
    "configuration.validation.topic": "Enter the main review topic or research question.",
    "configuration.validation.dimensions": "Select at least one review dimension.",
    "configuration.validation.invalid": "Review configuration is invalid. Check the topic and canonical dimensions.",
    "configuration.validation.ready": "Review configuration is complete. Continue when ready.",
    "result.generate": "Generate literature review",
    "result.retry": "Retry review generation",
    "result.status.empty": "Generate the review when the selected papers and configuration are ready.",
    "result.status.ready": "The review and deterministic exports are ready.",
    "result.progress.preparing_papers": "Preparing papers",
    "result.progress.preparing_index": "Preparing search index",
    "result.progress.analyzing": "Analyzing dimensions",
    "result.progress.writing": "Writing review",
    "result.selected.heading": "Selected papers",
    "result.references.heading": "References",
    "result.warning": "Some selected dimensions were incomplete or used fallback output. Verify the draft against the cited papers.",
    "result.disclaimer": "Generated draft requiring human verification. This is not a systematic review or publication-ready manuscript.",
    "result.download.markdown": "Download review Markdown",
    "result.download.bibtex": "Download BibTeX",
    "result.download.latex": "Download LaTeX",
    "result.recovery.configuration_invalid": "Return to Review configuration and complete every required field before generating.",
    "result.recovery.generation_failed": "The literature review could not be generated. Check the selection and click Generate again.",
    "result.recovery.runtime_missing": "The saved review is no longer available in this session. Click Generate again.",
    "result.recovery.projection_failed": "The review result could not be displayed safely. Return to Review configuration before generating again.",
}

_VI = {
    "app.title": "StructLitRAG",
    "app.subtitle": "Tạo bản nháp tổng quan tài liệu qua ba bước rõ ràng.",
    "a11y.skip_to_workspace": "Chuyển đến không gian tổng quan",
    "a11y.workspace": "Không gian tổng quan tài liệu",
    "a11y.paper_status": "Trạng thái khám phá bài báo",
    "a11y.basket_status": "Trạng thái bài báo đã chọn",
    "a11y.configuration_status": "Trạng thái cấu hình tổng quan",
    "a11y.result_status": "Trạng thái tạo bản tổng quan",
    "a11y.result_progress": "Tiến trình tạo bản tổng quan",
    "a11y.result_warning": "Cảnh báo chất lượng bản tổng quan",
    "a11y.downloads": "Tệp tải xuống của bản tổng quan",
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
    "pane.configuration.description": "Đặt câu hỏi tổng quan độc lập với chủ đề khám phá và chọn các khía cạnh cần phân tích.",
    "pane.review.name": "Tổng quan và xuất tệp",
    "pane.review.title": "3. Tổng quan và xuất tệp",
    "pane.review.description": "Chủ động tạo một bản tổng quan, đọc kết quả chỉ từ các bài đã chọn và tải các tệp xuất xác định.",
    "nav.back": "Quay lại",
    "nav.next": "Tiếp theo",
    "nav.start_another": "Bắt đầu bản tổng quan khác",
    "nav.reset_notice": "Bản tổng quan mới đã sẵn sàng. Tùy chọn ngôn ngữ và giao diện được giữ nguyên.",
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
    "papers.search.loading": "Đang tìm siêu dữ liệu arXiv. Không có bài báo nào được tải xuống.",
    "papers.search.retry": "Thử tìm lại trên arXiv",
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
    "papers.card.multiple_authors_suffix": " và cộng sự",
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
    "configuration.topic.label": "Chủ đề chính hoặc câu hỏi nghiên cứu",
    "configuration.topic.placeholder": "Ví dụ: Các phương pháp đã chọn khác nhau như thế nào?",
    "configuration.topic.info": "Bắt buộc. Chủ đề khám phá không được tự động sử dụng.",
    "configuration.dimensions.label": "Khía cạnh tổng quan",
    "configuration.dimensions.info": "Chọn ít nhất một khía cạnh. Mặc định chọn đủ năm khía cạnh.",
    "configuration.dimension.problem": "Vấn đề",
    "configuration.dimension.method": "Phương pháp",
    "configuration.dimension.dataset": "Tập dữ liệu",
    "configuration.dimension.results": "Kết quả",
    "configuration.dimension.limitations": "Hạn chế",
    "configuration.basket.heading": "Bài báo đã chọn (chỉ đọc)",
    "configuration.return_to_papers": "Quay lại Bài báo",
    "configuration.validation.papers": "Quay lại Bài báo và chọn ít nhất hai bài trước khi tiếp tục.",
    "configuration.validation.runtime": "Một số chi tiết bài báo đã chọn không sẵn có. Hãy quay lại Bài báo để khôi phục hoặc xóa chúng.",
    "configuration.validation.topic": "Hãy nhập chủ đề chính hoặc câu hỏi nghiên cứu.",
    "configuration.validation.dimensions": "Hãy chọn ít nhất một khía cạnh tổng quan.",
    "configuration.validation.invalid": "Cấu hình tổng quan không hợp lệ. Hãy kiểm tra chủ đề và các khía cạnh chuẩn.",
    "configuration.validation.ready": "Cấu hình tổng quan đã hoàn tất. Tiếp tục khi bạn sẵn sàng.",
    "result.generate": "Tạo bản tổng quan tài liệu",
    "result.retry": "Thử tạo lại bản tổng quan",
    "result.status.empty": "Hãy tạo bản tổng quan khi các bài đã chọn và cấu hình đã sẵn sàng.",
    "result.status.ready": "Bản tổng quan và các tệp xuất xác định đã sẵn sàng.",
    "result.progress.preparing_papers": "Đang chuẩn bị bài báo",
    "result.progress.preparing_index": "Đang chuẩn bị chỉ mục tìm kiếm",
    "result.progress.analyzing": "Đang phân tích các khía cạnh",
    "result.progress.writing": "Đang viết bản tổng quan",
    "result.selected.heading": "Bài báo đã chọn",
    "result.references.heading": "Tài liệu tham khảo",
    "result.warning": "Một số khía cạnh đã chọn chưa hoàn tất hoặc dùng kết quả dự phòng. Hãy đối chiếu bản nháp với các bài được trích dẫn.",
    "result.disclaimer": "Bản nháp được tạo tự động và cần con người kiểm tra. Đây không phải là tổng quan có hệ thống hay bản thảo sẵn sàng xuất bản.",
    "result.download.markdown": "Tải bản tổng quan Markdown",
    "result.download.bibtex": "Tải BibTeX",
    "result.download.latex": "Tải LaTeX",
    "result.recovery.configuration_invalid": "Hãy quay lại Cấu hình tổng quan và hoàn tất mọi trường bắt buộc trước khi tạo.",
    "result.recovery.generation_failed": "Không thể tạo bản tổng quan. Hãy kiểm tra lựa chọn và nhấn Tạo lại.",
    "result.recovery.runtime_missing": "Bản tổng quan đã lưu không còn sẵn có trong phiên này. Hãy nhấn Tạo lại.",
    "result.recovery.projection_failed": "Không thể hiển thị kết quả một cách an toàn. Hãy quay lại Cấu hình tổng quan trước khi tạo lại.",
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

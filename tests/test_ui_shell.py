from app.paper_discovery import PaperDiscoveryServices
from app.review_runtime import ReviewGenerationServices, ReviewRuntimeRegistry
from app.search_runtime import PaperDiscoveryRuntimeRegistry
from app.ui.app import build_app


def _app():
    return build_app(
        paper_services=PaperDiscoveryServices(
            PaperDiscoveryRuntimeRegistry(),
            lambda _request: None,
        ),
        review_services=ReviewGenerationServices(
            ReviewRuntimeRegistry(),
            lambda _authority, _papers, _progress: None,
        ),
    )


def test_new_shell_has_icon_toggles_and_no_source_or_status_bar() -> None:
    app = _app()
    inventory = app.structlitrag_inventory
    assert inventory["steps"] == ("papers", "configuration", "results")
    assert inventory["public_source"] == "arxiv"
    assert inventory["topbar_controls"] == (
        "locale_toggle",
        "appearance_toggle",
    )
    assert inventory["status_bar"] is False

    config = app.get_config_file()
    components = config["components"]
    by_id = {
        component.get("props", {}).get("elem_id"): component
        for component in components
    }
    assert "structlitrag-paper-source" not in by_id
    assert "structlitrag-stepper" not in by_id
    assert "structlitrag-locale" in by_id
    assert "structlitrag-appearance" in by_id
    assert "structlitrag-result-view" in by_id
    assert "structlitrag-search" in by_id
    assert "structlitrag-matrix" in by_id
    assert "structlitrag-related-work" in by_id
    assert "structlitrag-references" in by_id

    locale_choices = by_id["structlitrag-locale"]["props"]["choices"]
    appearance_choices = by_id["structlitrag-appearance"]["props"]["choices"]
    assert locale_choices == [("EN", "en"), ("VI", "vi")]
    assert appearance_choices == [("☀", "light"), ("☾", "dark")]


def test_shell_css_contains_gradient_pills_matrix_and_full_width() -> None:
    css = _app().structlitrag_css
    assert "linear-gradient" in css
    assert "max-width: none" in css
    assert "border-radius: var(--slr-radius-button)" in css
    assert ".slr-switch" in css
    assert ".slr-switch .wrap::before" in css
    assert "translateX(40px)" in css
    assert 'input[type="radio"]' in css
    assert ".slr-matrix" in css
    assert ":focus-visible" in css
    assert "#structlitrag-search button" in css
    assert "#structlitrag-related-work .prose" in css
    assert "#structlitrag-references .prose" in css
    assert ".slr-result-panel" in css
    assert "backdrop-filter: none" in css


def test_generate_enters_results_before_backend_completion(monkeypatch) -> None:
    from types import SimpleNamespace

    import app.ui.app as ui_app
    from app.review_authority import validate_review_configuration
    from app.ui.state import (
        add_basket_identity,
        new_ui_state,
        set_review_configuration,
    )

    app = _app()
    generate = next(
        dependency.fn
        for dependency in app.fns.values()
        if getattr(dependency.fn, "__name__", "") == "generate_callback"
    )

    state = new_ui_state()
    state = add_basket_identity(
        state,
        paper_id="2501.00001v1",
        source_version="v1",
    )
    state = add_basket_identity(
        state,
        paper_id="2501.00002v1",
        source_version="v1",
    )
    state = set_review_configuration(
        state,
        topic="grounded review",
        dimensions=("Problem",),
    )
    validation = validate_review_configuration(
        basket_identities=state["basket_identities"],
        topic="grounded review",
        dimensions=("Problem",),
        search_summaries=(),
        basket_runtime_ready=True,
    )
    assert validation.authority is not None

    fake_result = SimpleNamespace(
        result_id="r" * 64,
        request=SimpleNamespace(request_id="q" * 64),
    )
    fake_public = SimpleNamespace(
        matrix=SimpleNamespace(
            topic="grounded review",
            rows=(1, 2),
            dimensions=("Problem",),
        ),
        related_work=SimpleNamespace(
            review_display_markdown="review",
            references=("reference",),
        ),
        export=lambda _kind: SimpleNamespace(
            payload=b"x",
            filename="result.txt",
            mime="text/plain",
        ),
    )

    monkeypatch.setattr(ui_app, "_configuration_validation", lambda *_args: validation)
    monkeypatch.setattr(
        ui_app,
        "run_review_generation",
        lambda *_args, **_kwargs: SimpleNamespace(result=fake_result),
    )
    monkeypatch.setattr(
        ui_app,
        "build_public_workspace_result",
        lambda *_args, **_kwargs: fake_public,
    )
    monkeypatch.setattr(ui_app, "_matrix_html", lambda *_args: "matrix")
    monkeypatch.setattr(ui_app, "references_markdown", lambda *_args: "references")
    monkeypatch.setattr(ui_app, "download_html", lambda *_args, **_kwargs: "download")

    emissions = list(generate(state))

    assert len(emissions) == 2
    first, completed = emissions
    assert first[0]["active_step"] == "results"
    assert first[3]["visible"] is True
    assert first[5]["visible"] is True
    assert first[8]["visible"] is False
    assert first[15]["visible"] is False
    assert completed[0]["active_step"] == "results"
    assert completed[5]["visible"] is False
    assert completed[8]["visible"] is True
    assert completed[10] == "matrix"
    assert completed[15]["visible"] is True


def test_generation_failure_hides_result_actions_and_exposes_only_recovery(
    monkeypatch,
) -> None:
    import app.ui.app as ui_app
    from app.review_authority import validate_review_configuration
    from app.ui.state import (
        add_basket_identity,
        new_ui_state,
        set_review_configuration,
    )

    app = _app()
    generate = next(
        dependency.fn
        for dependency in app.fns.values()
        if getattr(dependency.fn, "__name__", "") == "generate_callback"
    )

    state = new_ui_state()
    for paper_id in ("2501.00001v1", "2501.00002v1"):
        state = add_basket_identity(
            state,
            paper_id=paper_id,
            source_version="v1",
        )
    state = set_review_configuration(
        state,
        topic="grounded review",
        dimensions=("Problem",),
    )
    validation = validate_review_configuration(
        basket_identities=state["basket_identities"],
        topic="grounded review",
        dimensions=("Problem",),
        search_summaries=(),
        basket_runtime_ready=True,
    )
    monkeypatch.setattr(ui_app, "_configuration_validation", lambda *_args: validation)
    monkeypatch.setattr(
        ui_app,
        "run_review_generation",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("failed")),
    )

    emissions = list(generate(state))

    assert len(emissions) == 2
    failed = emissions[-1]
    assert failed[0]["result_status"] == "failed"
    assert failed[5]["visible"] is False
    assert failed[6]["visible"] is True
    assert failed[7]["visible"] is True
    assert failed[8]["visible"] is False
    assert failed[15]["visible"] is False


def test_slider_uses_one_rounded_pill_border_without_square_outline() -> None:
    from app.ui.styles import BASE_CSS

    assert ".slr-switch .wrap" in BASE_CSS
    assert "border: 1px solid" in BASE_CSS
    assert "border-radius: 999px" in BASE_CSS
    assert "outline: 1px solid" not in BASE_CSS
    assert "var(--slr-border-strong)" in BASE_CSS
    assert "grid-template-columns: repeat(2, 40px)" in BASE_CSS
    assert "width: 86px" in BASE_CSS
    assert "height: 38px" in BASE_CSS
    assert "place-items: center" in BASE_CSS
    assert "translateX(40px)" in BASE_CSS
    assert ".slr-switch label > span" in BASE_CSS

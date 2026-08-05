"""StructLitRAG public Gradio entry point."""

from app.ui.app import build_app
from app.ui.app import component_inventory as component_inventory
from app.ui.styles import BASE_CSS

demo = build_app()


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        share=False,
        show_error=False,
        width="100%",
        footer_links=[],
        css=BASE_CSS,
    )


__all__ = ["build_app", "component_inventory", "demo"]

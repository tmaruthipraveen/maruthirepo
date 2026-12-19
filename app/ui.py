import gradio as gr

from app.agent.llm import MissingAPIKeyError, is_openrouter_configured
from app.config import get_settings
from app.routers import product as product_router

GRADIO_THEME = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate")

GRADIO_CSS = """
.status-banner {
    padding: 10px 14px;
    border-radius: 10px;
    background: var(--block-background-fill);
    border: 1px solid var(--border-color-primary);
    font-size: 0.92rem;
}
.metric-box textarea {
    font-size: 1.25rem !important;
    font-weight: 700 !important;
    text-align: center !important;
}
"""


def get_status_markdown() -> str:
    """Return a concise status bar showing model, OpenRouter, and LangSmith state."""
    settings = get_settings()
    openrouter_ok = is_openrouter_configured(settings.openrouter_api_key)
    tracing_ok = bool(settings.langsmith_tracing and settings.langsmith_api_key)

    openrouter_badge = "OpenRouter: Ready" if openrouter_ok else "OpenRouter: Key missing"
    tracing_badge = (
        f"LangSmith: On (`{settings.langsmith_project}`)"
        if tracing_ok
        else "LangSmith: Off"
    )
    return (
        f"**Model:** `{settings.llm_model}` &nbsp;|&nbsp; "
        f"**{openrouter_badge}** &nbsp;|&nbsp; "
        f"**{tracing_badge}** &nbsp;|&nbsp; "
        f"[API Docs](/docs)"
    )


def generate_for_ui(
    product_name: str,
    quality_threshold: int,
    max_iterations: int,
) -> tuple[str, str, str, str, str, str, str, str, str]:
    """Run the LangGraph product description workflow and format outputs for Gradio."""
    cleaned_name = (product_name or "").strip()
    if not cleaned_name:
        return (
            "",
            "—",
            "—",
            "",
            "",
            "",
            "",
            "",
            "Please enter a product name before generating.",
        )

    initial_state = product_router.build_initial_state(
        product_name=cleaned_name,
        quality_threshold=int(quality_threshold),
        max_iterations=int(max_iterations),
    )

    try:
        workflow = product_router.get_compiled_workflow()
        result = workflow.invoke(initial_state)
        response = product_router.to_response(result)
    except MissingAPIKeyError as exc:
        return "", "—", "—", "", "", "", "", "", f"Configuration error: {exc}"
    except Exception as exc:
        return "", "—", "—", "", "", "", "", "", f"Agent execution failed: {exc}"

    return (
        response.final_description,
        f"{response.quality_score} / 10",
        str(response.iterations),
        response.basic_description,
        response.features_benefits,
        response.target_audience,
        response.seo_keywords,
        response.marketing_message,
        f"Generated description for **{response.product_name}**.",
    )


def clear_outputs() -> tuple[str, int, int, str, str, str, str, str, str, str, str, str]:
    settings = get_settings()
    return (
        "",
        settings.quality_threshold,
        settings.max_improve_iterations,
        "",
        "—",
        "—",
        "",
        "",
        "",
        "",
        "",
        "",
    )


def build_gradio_app() -> gr.Blocks:
    """Create the Gradio Blocks interface for the Product Description Agent."""
    settings = get_settings()

    with gr.Blocks(title=f"{settings.app_name} — Gradio UI") as demo:
        gr.Markdown(
            f"# {settings.app_name}\n"
            "Generate polished product descriptions powered by a parallel fan-out/fan-in "
            "LangGraph workflow with an automated quality improvement loop."
        )
        gr.Markdown(value=get_status_markdown, elem_classes=["status-banner"])

        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                product_name = gr.Textbox(
                    label="Product Name",
                    placeholder="e.g., Smart Water Bottle",
                    max_length=200,
                )
                quality_threshold = gr.Slider(
                    minimum=1,
                    maximum=10,
                    step=1,
                    value=settings.quality_threshold,
                    label="Quality Threshold",
                    info="Minimum score (1–10) required to stop the improvement loop.",
                )
                max_iterations = gr.Slider(
                    minimum=1,
                    maximum=20,
                    step=1,
                    value=settings.max_improve_iterations,
                    label="Max Iterations",
                    info="Maximum quality evaluation/improvement cycles.",
                )

                with gr.Row():
                    generate_btn = gr.Button("Generate Description", variant="primary")
                    clear_btn = gr.Button("Clear", variant="secondary")

                gr.Examples(
                    examples=[
                        ["Smart Water Bottle", 6, 5],
                        ["Noise-Cancelling Wireless Headphones", 7, 5],
                        ["Ergonomic Standing Desk", 6, 4],
                    ],
                    inputs=[product_name, quality_threshold, max_iterations],
                    label="Quick Examples",
                )

                status_message = gr.Markdown("")

            with gr.Column(scale=2):
                final_description = gr.Textbox(
                    label="Final Polished Description",
                    lines=7,
                    interactive=False,
                    buttons=["copy"],
                )

                with gr.Row():
                    quality_score = gr.Textbox(
                        label="Quality Score",
                        value="—",
                        interactive=False,
                        elem_classes=["metric-box"],
                    )
                    iterations = gr.Textbox(
                        label="Iterations",
                        value="—",
                        interactive=False,
                        elem_classes=["metric-box"],
                    )

                with gr.Accordion("Intermediate Agent Outputs", open=False):
                    with gr.Tabs():
                        with gr.Tab("Basic Description"):
                            basic_description = gr.Textbox(
                                label="Basic Description",
                                lines=4,
                                interactive=False,
                                buttons=["copy"],
                            )
                        with gr.Tab("Features & Benefits"):
                            features_benefits = gr.Textbox(
                                label="Features & Benefits",
                                lines=5,
                                interactive=False,
                                buttons=["copy"],
                            )
                        with gr.Tab("Target Audience"):
                            target_audience = gr.Textbox(
                                label="Target Audience",
                                lines=4,
                                interactive=False,
                                buttons=["copy"],
                            )
                        with gr.Tab("SEO Keywords"):
                            seo_keywords = gr.Textbox(
                                label="SEO Keywords",
                                lines=3,
                                interactive=False,
                                buttons=["copy"],
                            )
                        with gr.Tab("Marketing Message"):
                            marketing_message = gr.Textbox(
                                label="Marketing Message",
                                lines=4,
                                interactive=False,
                                buttons=["copy"],
                            )

        outputs = [
            final_description,
            quality_score,
            iterations,
            basic_description,
            features_benefits,
            target_audience,
            seo_keywords,
            marketing_message,
            status_message,
        ]

        generate_btn.click(
            fn=generate_for_ui,
            inputs=[product_name, quality_threshold, max_iterations],
            outputs=outputs,
        )
        product_name.submit(
            fn=generate_for_ui,
            inputs=[product_name, quality_threshold, max_iterations],
            outputs=outputs,
        )
        clear_btn.click(
            fn=clear_outputs,
            inputs=None,
            outputs=[product_name, quality_threshold, max_iterations, *outputs],
        )

    return demo


if __name__ == "__main__":
    build_gradio_app().launch(
        server_name="0.0.0.0",
        server_port=7860,
        theme=GRADIO_THEME,
        css=GRADIO_CSS,
    )

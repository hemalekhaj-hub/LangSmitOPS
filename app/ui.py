"""Gradio UI for the Product Description Agent.

Mounted inside the FastAPI app at /ui, so it runs on the same port (8000) and
needs no extra firewall rule. It streams progress node by node.
"""
import gradio as gr

from app.config import settings
from app.graph import get_workflow
from app.state import State

STEP_LABELS = {
    "basic": "Drafting the basic description",
    "features": "Listing features and benefits",
    "audience": "Identifying the target audience",
    "seo": "Generating SEO keywords",
    "marketing": "Writing the marketing message",
    "final": "Polishing the final description",
    "evaluate": "Scoring the quality",
    "improve": "Improving the description",
}

EXAMPLES = [["Smart Water Bottle"], ["Noise Cancelling Headphones"], ["Standing Desk"], ["Electric Kettle"]]


def _initial_state(product_name: str) -> State:
    return {
        "product_name": product_name,
        "basic_description": "",
        "features_benefits": "",
        "target_audience": "",
        "seo_keywords": "",
        "marketing_message": "",
        "final_description": "",
        "quality_score": 0,
        "improvement_count": 0,
    }


def _render(state: State, status: str):
    """Map the agent state to the UI output components (order matters)."""
    scored = state["quality_score"] > 0
    return (
        status,
        state["final_description"],
        f"{state['quality_score']} / 10" if scored else "-",
        str(state["improvement_count"]) if scored else "-",
        state["basic_description"],
        state["features_benefits"],
        state["target_audience"],
        state["seo_keywords"],
        state["marketing_message"],
    )


async def run_agent(product_name: str):
    name = (product_name or "").strip()
    if len(name) < 2:
        raise gr.Error("Please enter a product name (at least 2 characters).")
    if not settings.openrouter_api_key:
        raise gr.Error("OPENROUTER_API_KEY is not set on the server. Add it to the .env file.")

    state = _initial_state(name)
    yield _render(state, "Starting...")

    try:
        async for chunk in get_workflow().astream(state, stream_mode="updates"):
            for node, update in chunk.items():
                if update:
                    state.update(update)
                label = STEP_LABELS.get(node, node)
                yield _render(state, f"Done: {label}")
    except Exception as exc:
        raise gr.Error(f"Agent run failed: {exc}") from exc

    yield _render(state, "Finished")


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Product Description Agent") as demo:
        gr.Markdown(
            "# Product Description Agent\n"
            "Enter a product name. The agent drafts a description, adds features, "
            "audience and SEO keywords in parallel, then polishes and scores the result."
        )

        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                product = gr.Textbox(label="Product name", placeholder="e.g. Smart Water Bottle", max_lines=1)
                run_btn = gr.Button("Generate description", variant="primary")
                gr.Examples(examples=EXAMPLES, inputs=product, label="Try an example")
                status = gr.Textbox(label="Status", interactive=False)
                with gr.Row():
                    score = gr.Textbox(label="Quality score", interactive=False)
                    improvements = gr.Textbox(label="Improvement rounds", interactive=False)

            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.Tab("Final description"):
                        final = gr.Markdown(label="Final description")
                    with gr.Tab("Pipeline steps"):
                        with gr.Accordion("1. Basic description", open=False):
                            basic = gr.Markdown()
                        with gr.Accordion("2. Features and benefits", open=False):
                            features = gr.Markdown()
                        with gr.Accordion("3. Target audience", open=False):
                            audience = gr.Markdown()
                        with gr.Accordion("4. SEO keywords", open=False):
                            seo = gr.Markdown()
                        with gr.Accordion("5. Marketing message", open=False):
                            marketing = gr.Markdown()

        outputs = [status, final, score, improvements, basic, features, audience, seo, marketing]
        run_btn.click(run_agent, inputs=product, outputs=outputs)
        product.submit(run_agent, inputs=product, outputs=outputs)

    return demo

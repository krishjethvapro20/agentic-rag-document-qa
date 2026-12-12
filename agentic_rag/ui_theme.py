"""Dark theme and CSS for the Gradio UI (visual only, no logic)."""
import gradio as gr

THEME = gr.themes.Base(
    primary_hue="indigo",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_md,
).set(
    body_background_fill="#0e1116",
    body_background_fill_dark="#0e1116",
    body_text_color="#e6e8ee",
    body_text_color_dark="#e6e8ee",
    block_background_fill="#161b22",
    block_background_fill_dark="#161b22",
    block_border_color="#262d38",
    block_border_color_dark="#262d38",
    block_label_background_fill="#161b22",
    block_label_background_fill_dark="#161b22",
    block_label_text_color="#9aa4b2",
    block_label_text_color_dark="#9aa4b2",
    input_background_fill="#0e1116",
    input_background_fill_dark="#0e1116",
    input_border_color="#2d3542",
    input_border_color_dark="#2d3542",
    button_primary_background_fill="#4f5bd5",
    button_primary_background_fill_dark="#4f5bd5",
    button_primary_background_fill_hover="#6370e6",
    button_primary_background_fill_hover_dark="#6370e6",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#ffffff",
    button_secondary_background_fill="#1d2430",
    button_secondary_background_fill_dark="#1d2430",
    button_secondary_background_fill_hover="#262f3d",
    button_secondary_background_fill_hover_dark="#262f3d",
    button_secondary_text_color="#e6e8ee",
    button_secondary_text_color_dark="#e6e8ee",
    border_color_primary="#262d38",
    border_color_primary_dark="#262d38",
)

UI_CSS = """
.gradio-container { max-width: 100% !important; padding: 0 24px !important; }
h1 { font-size: 1.6rem !important; font-weight: 650 !important; letter-spacing: -0.01em; margin-bottom: 2px !important; }
h3 { font-size: 0.78rem !important; font-weight: 600 !important; text-transform: uppercase;
     letter-spacing: 0.08em; color: #9aa4b2 !important; margin: 14px 0 6px 0 !important; }
em { color: #9aa4b2; }
button { font-weight: 500 !important; }
button.sm, .chip { text-align: left !important; white-space: normal !important; line-height: 1.35 !important;
     padding: 10px 14px !important; border-radius: 10px !important; font-size: 0.85rem !important;
     background: #161b22 !important; border: 1px solid #2d3542 !important; color: #c9d1dc !important; }
.chip:hover { border-color: #4f5bd5 !important; color: #ffffff !important; }
.danger { border-color: #7a2e35 !important; color: #f0868f !important; background: transparent !important; }
.danger:hover { background: #2a1519 !important; }
.prose table, table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
.prose th, th { text-align: left; color: #9aa4b2; font-weight: 600; border-bottom: 1px solid #2d3542 !important;
     background: transparent !important; padding: 6px 8px !important; }
.prose td, td { border-bottom: 1px solid #1f2630 !important; padding: 6px 8px !important; }
.prose code, code { background: #0e1116 !important; color: #b8c2ff !important; border-radius: 4px; padding: 1px 5px; }
.trace-details { background-color: #0e1116 !important; border: 1px solid #2d3542 !important; border-radius: 8px !important; }
.trace-details summary { color: #9aa4b2 !important; }
.trace-content, .trace-item { color: #c9d1dc !important; }
.message, .bubble-wrap .message { font-size: 0.94rem; line-height: 1.55; }
"""

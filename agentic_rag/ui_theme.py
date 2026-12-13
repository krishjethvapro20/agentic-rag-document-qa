"""Dark theme and CSS for the Gradio UI (visual only, no logic)."""
import gradio as gr

BG = "#0d1117"        # page
PANEL = "#151b23"     # cards and blocks
RAISED = "#1c2430"    # assistant bubble, table header
BORDER = "#2b3442"
TEXT = "#e8ebf1"
MUTED = "#9aa4b2"
ACCENT = "#5865f2"
ACCENT_HOVER = "#6f7bff"

THEME = gr.themes.Base(
    primary_hue="indigo",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_md,
).set(
    body_background_fill=BG, body_background_fill_dark=BG,
    body_text_color=TEXT, body_text_color_dark=TEXT,
    body_text_color_subdued=MUTED, body_text_color_subdued_dark=MUTED,
    background_fill_primary=PANEL, background_fill_primary_dark=PANEL,
    background_fill_secondary=RAISED, background_fill_secondary_dark=RAISED,
    block_background_fill=PANEL, block_background_fill_dark=PANEL,
    block_border_color=BORDER, block_border_color_dark=BORDER,
    block_label_background_fill=PANEL, block_label_background_fill_dark=PANEL,
    block_label_text_color=MUTED, block_label_text_color_dark=MUTED,
    panel_background_fill=PANEL, panel_background_fill_dark=PANEL,
    color_accent_soft="#2a3190", color_accent_soft_dark="#2a3190",
    input_background_fill=BG, input_background_fill_dark=BG,
    input_border_color=BORDER, input_border_color_dark=BORDER,
    table_even_background_fill=PANEL, table_even_background_fill_dark=PANEL,
    table_odd_background_fill="#19212b", table_odd_background_fill_dark="#19212b",
    table_border_color=BORDER, table_border_color_dark=BORDER,
    code_background_fill=BG, code_background_fill_dark=BG,
    button_primary_background_fill=ACCENT, button_primary_background_fill_dark=ACCENT,
    button_primary_background_fill_hover=ACCENT_HOVER, button_primary_background_fill_hover_dark=ACCENT_HOVER,
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
    button_secondary_background_fill=RAISED, button_secondary_background_fill_dark=RAISED,
    button_secondary_background_fill_hover="#263041", button_secondary_background_fill_hover_dark="#263041",
    button_secondary_text_color=TEXT, button_secondary_text_color_dark=TEXT,
    border_color_primary=BORDER, border_color_primary_dark=BORDER,
)

UI_CSS = """
/* Force one dark palette, whatever mode the browser is in */
:root, .gradio-container, .gradio-container.dark {
  color-scheme: dark;
  --background-fill-primary: #151b23;
  --background-fill-secondary: #1c2430;
  --body-background-fill: #0d1117;
  --body-text-color: #e8ebf1;
  --body-text-color-subdued: #9aa4b2;
  --block-background-fill: #151b23;
  --panel-background-fill: #151b23;
  --input-background-fill: #0d1117;
  --table-even-background-fill: #151b23;
  --table-odd-background-fill: #19212b;
  --border-color-primary: #2b3442;
  --color-accent-soft: #2a3190;
}
.gradio-container { max-width: 100% !important; padding: 0 28px 24px 28px !important; background: #0d1117 !important; }

/* Headings */
h1 { font-size: 1.7rem !important; font-weight: 700 !important; letter-spacing: -0.02em; margin: 14px 0 2px 0 !important; color: #ffffff !important; }
h3 { font-size: 0.74rem !important; font-weight: 700 !important; text-transform: uppercase;
     letter-spacing: 0.1em; color: #8b95a5 !important; margin: 4px 0 8px 0 !important; }
em { color: #9aa4b2; }
button { font-weight: 550 !important; }

/* Cards */
.block, .form, .panel { border-color: #2b3442 !important; }
.block { border-radius: 14px !important; }

/* Example question chips */
button.sm, .chip { text-align: left !important; white-space: normal !important; line-height: 1.4 !important;
     padding: 12px 16px !important; border-radius: 12px !important; font-size: 0.85rem !important;
     background: #151b23 !important; border: 1px solid #2b3442 !important; color: #c9d1dc !important; }
button.sm:hover, .chip:hover { border-color: #5865f2 !important; color: #ffffff !important; background: #1a2230 !important; }
.danger { border-color: #7a2e35 !important; color: #f0868f !important; background: transparent !important; }
.danger:hover { background: #2a1519 !important; }

/* Chat bubbles */
[data-testid="bot"], .message.bot, .bot.message {
  background: #1c2430 !important; color: #e8ebf1 !important;
  border: 1px solid #2b3442 !important; border-radius: 16px 16px 16px 4px !important; }
[data-testid="user"], .message.user, .user.message {
  background: #3d47c9 !important; color: #ffffff !important;
  border: 1px solid #5865f2 !important; border-radius: 16px 16px 4px 16px !important; }
.message, .bubble-wrap .message { font-size: 0.95rem; line-height: 1.6; padding: 12px 16px !important; }
[data-testid="bot"] p, [data-testid="bot"] li, [data-testid="bot"] span, [data-testid="bot"] strong { color: #e8ebf1; }
[data-testid="user"] p, [data-testid="user"] span { color: #ffffff; }
[data-testid="bot"] a { color: #9fb0ff !important; }

/* Trace card inside the answer */
.trace-details { margin-top: 12px; background: #11161d !important; border: 1px solid #2b3442 !important;
     border-radius: 10px !important; padding: 8px 14px !important; }
.trace-details summary { cursor: pointer; color: #9aa4b2 !important; font-weight: 600; font-size: 0.82rem; }
.trace-content, .trace-item, .trace-details li, .trace-details p, .trace-details span { color: #c9d1dc !important; font-size: 0.82rem; }
.trace-details code { background: #0d1117 !important; color: #b8c2ff !important; }

/* Upload box */
.file-preview, .file-preview tr, .file-preview td, .file-preview-holder, .upload-container, .file-preview a {
  background: #0d1117 !important; color: #c9d1dc !important; }
.file-preview td { border-color: #2b3442 !important; }
.file-preview .filename, .file-preview a { color: #e8ebf1 !important; }
.file-preview .file-size { color: #9fb0ff !important; }

/* Tables and code */
.prose table, table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
.prose th, th { text-align: left; color: #8b95a5 !important; font-weight: 600; font-size: 0.74rem; text-transform: uppercase;
     letter-spacing: 0.06em; border-bottom: 1px solid #2b3442 !important; background: transparent !important; padding: 8px 10px !important; }
.prose td, td { border-bottom: 1px solid #1f2733 !important; padding: 9px 10px !important; color: #e8ebf1 !important; background: transparent !important; }
.prose code, code { background: #0d1117 !important; color: #b8c2ff !important; border-radius: 5px; padding: 1px 6px; }

/* Status badges in the documents table */
.badge { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.72rem; font-weight: 650; }
.badge.current { background: #12301f; color: #4ade80; border: 1px solid #1f5a37; }
.badge.superseded { background: #3a2a0d; color: #fbbf24; border: 1px solid #6b4d12; }

/* Inputs */
textarea, input[type="text"] { background: #0d1117 !important; color: #e8ebf1 !important; border-color: #2b3442 !important; }
textarea:focus, input[type="text"]:focus { border-color: #5865f2 !important; }

/* Round 2: compact header */
#top-bar { align-items: center !important; gap: 8px; }
#status-badge, #status-badge p { text-align: right; color: #9aa4b2 !important; font-size: 0.8rem; margin: 0 !important; }
#new-chat { min-height: 34px !important; max-width: 130px; margin-left: auto; }

/* Trace is shown inside the answer, so hide the duplicate accordion below the chat */
#latest-trace { display: none !important; }

/* User bubble: plain white text, no link look */
[data-testid="user"], [data-testid="user"] * { text-decoration: none !important; color: #ffffff !important; }

/* Retrieval confidence chip */
.chip-conf { display: inline-block; padding: 1px 10px; border-radius: 999px; font-size: 0.72rem; font-weight: 650; }
.chip-conf.high { background: #12301f; color: #4ade80; border: 1px solid #1f5a37; }
.chip-conf.uncertain { background: #3a2a0d; color: #fbbf24; border: 1px solid #6b4d12; }
.chip-conf.low { background: #3a1519; color: #f87171; border: 1px solid #7a2e35; }

/* Documents table: never cut the last column */
.prose { overflow-x: auto; }
.prose table { table-layout: auto; }
.prose th, .prose td { padding: 8px 6px !important; }
.prose td code { white-space: normal; word-break: break-all; }

/* User bubble: no underline, no link colour */
[class*="user"] p, [class*="user"] span, [class*="user"] div { text-decoration: none !important; border-bottom: none !important; color: #ffffff !important; }
"""

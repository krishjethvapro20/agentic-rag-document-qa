"""
Root Application Launcher
=========================
Launches the Agentic RAG Gradio application:
    python app.py
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Ensure Windows console supports UTF-8 encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from agentic_rag.app import create_demo, CUSTOM_CSS
from agentic_rag.ui_theme import THEME

if __name__ == "__main__":
    demo = create_demo()
    print("=" * 70)
    print("[STARTING APP] Starting Agentic RAG Web Interface on http://127.0.0.1:7860")
    print("=" * 70)
    demo.queue().launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        css=CUSTOM_CSS,
        theme=THEME,
    )

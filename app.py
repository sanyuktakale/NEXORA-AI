"""Initial Streamlit entrypoint for NEXORA AI (Cycle 1 environment setup)."""

from dotenv import load_dotenv
import streamlit as st


def main() -> None:
    """Render the initial NEXORA AI workspace placeholder page."""
    load_dotenv()

    st.set_page_config(
        page_title="NEXORA AI",
        layout="centered",
    )
    st.title("NEXORA AI")
    st.subheader("Your Personal AI Knowledge Workspace")
    st.info(
        "Cycle 1 setup complete: Python environment and Streamlit are running. "
        "AI and knowledge features will be added in upcoming cycles."
    )


if __name__ == "__main__":
    main()

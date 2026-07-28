"""Streamlit dashboard placeholder."""

from __future__ import annotations

import streamlit as st


def main() -> None:
    st.set_page_config(page_title="Henkel SOS", layout="wide")
    st.title("Henkel SOS")
    st.write("Dashboard local para revisar facings, SKUs y share-of-shelf.")


if __name__ == "__main__":
    main()

"""Page 3: Part C — Private University Research & Scoring Dashboard."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import config
from modules.ui_helpers import apply_theme, render_sidebar_system_status

st.set_page_config(
    page_title=f"University Research — {config.APP_NAME}",
    page_icon="🏛️",
    layout="wide",
)

apply_theme()
render_sidebar_system_status()

st.title("🏛️ Part C — Indian Private University Research")
st.caption(
    "25 real private & deemed-to-be universities in India scored out of 100 using "
    "publicly available information (official university websites & NIRF 2025 rankings)."
)

if not config.UNIVERSITY_CSV_PATH.exists():
    st.error(f"Research dataset not found at `{config.UNIVERSITY_CSV_PATH}`.")
    st.stop()

df = pd.read_csv(config.UNIVERSITY_CSV_PATH)

# Filters
f1, f2 = st.columns([2, 1])
with f1:
    states = ["All States"] + sorted(df["State"].dropna().unique().tolist())
    selected_state = st.selectbox("Filter by State", options=states)
with f2:
    search_q = st.text_input("Search university name", value="")

filtered = df.copy()
if selected_state != "All States":
    filtered = filtered[filtered["State"] == selected_state]
if search_q.strip():
    filtered = filtered[filtered["University Name"].str.contains(search_q.strip(), case=False, na=False)]

# Top KPIs
c1, c2, c3, c4 = st.columns(4)
c1.metric("Universities Analyzed", len(df))
c2.metric("States Covered", df["State"].nunique())
c3.metric("Highest Total Score", f"{df['Total Score (100)'].max():.0f} / 100")
c4.metric("Top Ranked", df.sort_values("Rank").iloc[0]["University Name"].split("(")[0].strip())

# Interactive Top-10 bar chart
st.markdown("### Top 10 Universities — Total Score Breakdown")
top10 = filtered.sort_values("Total Score (100)", ascending=False).head(10).iloc[::-1]

if not top10.empty:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    bars = ax.barh(top10["University Name"], top10["Total Score (100)"], color="#4F46E5")
    ax.set_xlim(0, 105)
    ax.set_xlabel("Total Score (out of 100)")
    ax.set_title("LocalCampus AI Target University Scoring (Top 10 Filtered)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, score in zip(bars, top10["Total Score (100)"]):
        ax.text(score + 1, bar.get_y() + bar.get_height() / 2, f"{score:.0f}", va="center", fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# Full Scoring Table
st.markdown("### Full University Scoring Table")
st.dataframe(
    filtered.sort_values("Rank"),
    use_container_width=True,
    hide_index=True,
    column_config={
        "Website": st.column_config.LinkColumn("Website"),
        "Evidence URL 1": st.column_config.LinkColumn("Evidence 1"),
        "Evidence URL 2": st.column_config.LinkColumn("Evidence 2"),
    },
)

# Scoring methodology & transparency note
with st.expander("📐 Scoring Methodology & Transparency Note", expanded=False):
    st.markdown(
        """
        Each university is scored out of **100 points** across six rubric criteria:

        | Criterion | Max Points | Basis |
        | --- | :---: | --- |
        | Academic & engineering reputation | 20 | NIRF 2025 Engineering / University ranking position & public standing |
        | AI & ML programmes | 20 | Publicly listed B.Tech/M.Tech/specialized AI, ML & Data Science degrees |
        | Research & innovation | 15 | Publicly reported research centres, NIRF research focus, doctoral ecosystem |
        | Computing infrastructure | 15 | Publicly disclosed HPC/AI labs (exact GPU counts marked unavailable where undisclosed) |
        | Placement & industry connections | 15 | Publicly reported tech recruitment & corporate partnerships |
        | Digital learning & AI readiness | 15 | LMS/online scale, interdisciplinary tech adoption & multi-campus digital need |

        **Transparency note:** Exact internal GPU counts, private AI budgets, and unpublished placement
        audits are explicitly noted as *"Not publicly disclosed"* rather than invented. Scores combine
        verified NIRF 2025 ranking tiers with qualitative rubric assessments grounded in official
        university portals.
        """
    )

# Download buttons
dl1, dl2 = st.columns(2)
dl1.download_button(
    "⬇️ Download CSV (university_scoring.csv)",
    data=config.UNIVERSITY_CSV_PATH.read_bytes(),
    file_name="university_scoring.csv",
    mime="text/csv",
    use_container_width=True,
)
if config.UNIVERSITY_XLSX_PATH.exists():
    dl2.download_button(
        "⬇️ Download Excel (university_scoring.xlsx)",
        data=config.UNIVERSITY_XLSX_PATH.read_bytes(),
        file_name="university_scoring.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

# Top-five analysis preview
top5_report_path = config.REPORTS_DIR / "top5_university_analysis.md"
if top5_report_path.exists():
    st.markdown("### Top-Five Analysis Report")
    st.markdown(top5_report_path.read_text(encoding="utf-8"))

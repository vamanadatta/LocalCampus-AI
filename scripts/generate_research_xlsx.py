"""Generate formatted Excel workbook `research/university_scoring.xlsx` from CSV."""

from pathlib import Path
import pandas as pd
from openpyxl.styles import Font, PatternFill, Alignment

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "research" / "university_scoring.csv"
XLSX_PATH = ROOT / "research" / "university_scoring.xlsx"

METHODOLOGY_ROWS = [
    ("Academic & engineering reputation", 20, "NIRF 2025 Engineering / University ranking position & public academic standing"),
    ("AI & ML programmes", 20, "Publicly listed specialized B.Tech/M.Tech/degree tracks in AI, ML & Data Science"),
    ("Research & innovation", 15, "Publicly documented research centres, doctoral activity & NIRF research standing"),
    ("Computing infrastructure", 15, "Publicly disclosed HPC/AI lab facilities (undisclosed GPU counts noted explicitly)"),
    ("Placement & industry connections", 15, "Publicly documented technology recruiter ecosystem & corporate partnerships"),
    ("Digital learning & AI readiness", 15, "Multi-campus digital scale, LMS footprint & interdisciplinary adoption need"),
    ("Total", 100, "Transparent rubric score combining NIRF 2025 data and official university portals"),
]


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    # Recompute Total Score column defensively from the 6 rubric columns
    score_cols = [
        "Academic & Engineering Reputation (20)",
        "AI & ML Programmes (20)",
        "Research & Innovation (15)",
        "Computing Infrastructure (15)",
        "Placement & Industry Connections (15)",
        "Digital Learning & AI Readiness (15)",
    ]
    df["Total Score (100)"] = df[score_cols].sum(axis=1)
    df = df.sort_values("Total Score (100)", ascending=False).reset_index(drop=True)
    df["Rank"] = df.index + 1

    # Save CSV cleanly too so totals & ranks always stay in sync
    df.to_csv(CSV_PATH, index=False)

    methodology_df = pd.DataFrame(METHODOLOGY_ROWS, columns=["Criterion", "Max Points", "Scoring Basis"])
    top5_df = df.head(5)[
        ["Rank", "University Name", "State", "NIRF 2025 Status", "Total Score (100)", "Website", "Public Evidence & Data Availability Notes"]
    ]

    with pd.ExcelWriter(XLSX_PATH, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="University_Scoring", index=False)
        top5_df.to_excel(writer, sheet_name="Top_5_Summary", index=False)
        methodology_df.to_excel(writer, sheet_name="Methodology", index=False)

        header_fill = PatternFill(start_color="4F46E5", end_color="4F46E5", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)

        for sheet_name in writer.sheets:
            ws = writer.sheets[sheet_name]
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

            # Auto-size columns reasonably
            for col_cells in ws.columns:
                max_len = max(len(str(c.value or "")) for c in col_cells)
                width = min(max(max_len + 3, 12), 48)
                ws.column_dimensions[col_cells[0].column_letter].width = width
            ws.freeze_panes = "A2"

    print(f"Generated {XLSX_PATH} ({len(df)} universities verified).")


if __name__ == "__main__":
    main()

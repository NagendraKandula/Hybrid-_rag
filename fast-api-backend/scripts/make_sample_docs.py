"""Creates samples/sample_financial_report.pdf and samples/sample_financials.xlsx
Known facts inside (use them to check retrieval):
  FY2024 total revenue = 10,840 INR crore (FY2023: 9,130), growth 18.7%
  Net profit FY2024 = 1,450 (FY2023: 1,030). Cloud segment grew 49.3%.
  Chart: revenue FY2020-FY2024 = 6,200 / 7,100 / 8,000 / 9,130 / 10,840"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = Path(__file__).resolve().parents[1] / "samples"
OUT.mkdir(exist_ok=True)
ss = getSampleStyleSheet()

LOREM_BIZ = ("Acme Industries Ltd operates three business segments: Retail, Cloud and Services. "
             "The company serves more than 40,000 enterprise and consumer customers across India and Southeast Asia. "
             "During the year the management focused on expanding the cloud platform, improving store productivity "
             "and reducing the cost of service delivery. ")
LOREM_MD = ("Revenue for the year ended 31 March 2024 grew strongly, led by the Cloud segment, which benefited from "
            "new enterprise contracts and higher usage. Retail revenue grew on the back of new stores and better "
            "same-store sales. Services revenue grew modestly as the company shifted towards higher margin projects. "
            "Operating expenses rose slower than revenue, which improved EBITDA margin. ")
LOREM_RISK = ("The company is exposed to several risks. Customer concentration in the Cloud segment could affect revenue "
              "if a large client reduces spending. Currency fluctuations affect the cost of imported hardware. "
              "Regulatory changes in data protection may increase compliance costs. Competition from global cloud "
              "providers may pressure pricing. Delays in new store openings could slow Retail growth. ")


def table(data, widths):
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey), ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                           ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]))
    return t


def make_chart(path):
    years = ["FY2020", "FY2021", "FY2022", "FY2023", "FY2024"]
    vals = [6200, 7100, 8000, 9130, 10840]
    fig, ax = plt.subplots(figsize=(6.5, 3.2), dpi=150)
    bars = ax.bar(years, vals, color="#3b6ea5")
    ax.set_title("Revenue trend FY2020-FY2024 (INR crore)")
    ax.set_ylabel("INR crore")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 120, f"{v:,}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_pdf():
    chart = OUT / "_chart.png"
    make_chart(chart)
    doc = SimpleDocTemplate(str(OUT / "sample_financial_report.pdf"), pagesize=A4, title="Acme Annual Report FY2024")
    s = []
    s += [Paragraph("Acme Industries Ltd - Annual Report FY2024", ss["Title"]),
          Paragraph("All figures are audited and stated in INR crore unless mentioned otherwise.", ss["Italic"]), Spacer(1, 12)]
    s += [Paragraph("1. Business Overview", ss["Heading1"])] + [Paragraph(LOREM_BIZ, ss["BodyText"]) for _ in range(4)]
    s += [Paragraph("2. Management Discussion", ss["Heading1"])] + [Paragraph(LOREM_MD, ss["BodyText"]) for _ in range(4)]
    s += [PageBreak(), Paragraph("3. Financial Highlights", ss["Heading1"]),
          Paragraph("Table 1: Revenue by segment (INR crore)", ss["Heading3"]),
          table([["Segment", "FY2024", "FY2023", "Growth %"],
                 ["Retail", "5,120", "4,480", "14.3%"], ["Cloud", "3,210", "2,150", "49.3%"],
                 ["Services", "1,870", "1,790", "4.5%"], ["Others", "640", "710", "(9.9)%"],
                 ["Total", "10,840", "9,130", "18.7%"]], [5 * cm, 3 * cm, 3 * cm, 3 * cm]),
          Spacer(1, 18), Paragraph("Table 2: Profit and loss summary (INR crore)", ss["Heading3"]),
          table([["Particulars", "FY2024", "FY2023"], ["Revenue", "10,840", "9,130"],
                 ["Operating expenses", "(8,120)", "(7,010)"], ["EBITDA", "2,720", "2,120"],
                 ["Depreciation", "(610)", "(540)"], ["Interest", "(180)", "(210)"],
                 ["Profit before tax", "1,930", "1,370"], ["Tax", "(480)", "(340)"],
                 ["Net profit", "1,450", "1,030"]], [6 * cm, 3 * cm, 3 * cm])]
    s += [PageBreak(), Paragraph("4. Revenue Trend", ss["Heading1"]),
          Paragraph("Revenue has grown every year over the last five years, reaching 10,840 crore in FY2024.", ss["BodyText"]),
          Image(str(chart), width=15 * cm, height=7.4 * cm),
          Paragraph("Figure 1: Revenue trend FY2020-FY2024 (INR crore)", ss["Italic"]),
          Paragraph("5. Risk Factors", ss["Heading1"])] + [Paragraph(LOREM_RISK, ss["BodyText"]) for _ in range(3)]
    s += [Paragraph("6. Outlook", ss["Heading1"]),
          Paragraph("Management expects revenue growth to remain in the mid-teens in FY2025, subject to the risks above. "
                    "Projections are unaudited and not guaranteed.", ss["BodyText"])]
    doc.build(s)
    chart.unlink()


def make_xlsx():
    rev = pd.DataFrame({"Segment": ["Retail", "Cloud", "Services", "Others"],
                        "FY2024": ["5,120", "3,210", "1,870", "640"], "FY2023": ["4,480", "2,150", "1,790", "710"]})
    exp = pd.DataFrame({"Particulars": ["Operating expenses", "Depreciation", "Interest", "Tax"],
                        "FY2024": ["(8,120)", "(610)", "(180)", "(480)"], "FY2023": ["(7,010)", "(540)", "(210)", "(340)"]})
    with pd.ExcelWriter(OUT / "sample_financials.xlsx") as w:
        rev.to_excel(w, sheet_name="Revenue", index=False)
        exp.to_excel(w, sheet_name="Expenses", index=False)


if __name__ == "__main__":
    make_pdf()
    make_xlsx()
    print("created:", *[p.name for p in OUT.iterdir()])

from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

OUT = Path("data/raw/SAMPLECO__Annual_Report__2024.pdf")
OUT.parent.mkdir(parents=True, exist_ok=True)

doc = SimpleDocTemplate(str(OUT), pagesize=letter)
styles = getSampleStyleSheet()
story = [
    Paragraph("SampleCo — Synthetic 2024 Annual Report", styles["Title"]),
    Paragraph("This document is synthetic and created only for testing the portfolio application.", styles["BodyText"]),
    Spacer(1, 12),
    Paragraph("Revenue", styles["Heading2"]),
    Paragraph("SampleCo reported revenue of $12.4 billion in 2024, compared with $10.0 billion in 2023. Revenue growth was driven by cloud software demand and international expansion.", styles["BodyText"]),
    Spacer(1, 12),
    Paragraph("Profitability", styles["Heading2"]),
    Paragraph("Operating income was $2.1 billion and operating margin was 16.9%. Management attributed margin improvement to operating leverage and lower infrastructure costs.", styles["BodyText"]),
    Spacer(1, 12),
    Paragraph("Cash Flow and Capital Allocation", styles["Heading2"]),
    Paragraph("Free cash flow was $1.7 billion. Capital expenditures were $0.8 billion, while research and development expense was $1.9 billion.", styles["BodyText"]),
    Spacer(1, 12),
    Paragraph("Risks", styles["Heading2"]),
    Paragraph("Key risks include competitive pressure, regulatory changes, technology execution risk, and geographic demand fluctuations.", styles["BodyText"]),
]
doc.build(story)
print(f"Created {OUT}")

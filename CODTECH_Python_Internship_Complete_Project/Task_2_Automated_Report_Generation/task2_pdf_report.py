"""
Task 2: Automated Report Generation

This script reads weather data from a CSV file, analyzes it,
and generates a formatted PDF report using ReportLab.

Deliverable:
- Python script
- Sample PDF report
"""

import os
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
    from reportlab.lib.units import inch
except ImportError:
    raise ImportError("Please install reportlab using: pip install reportlab")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def create_sample_weather_csv():
    """
    Creates sample weather CSV data if no CSV file is available.
    """
    times = pd.date_range(datetime.now().replace(minute=0, second=0, microsecond=0), periods=24, freq="H")
    df = pd.DataFrame({
        "time": times,
        "temperature_C": np.random.normal(30, 3, 24).round(1),
        "humidity_percent": np.random.randint(45, 85, 24),
        "wind_speed_kmph": np.random.normal(12, 4, 24).clip(1).round(1),
        "precipitation_probability_percent": np.random.randint(0, 80, 24),
        "city": "Delhi"
    })
    csv_path = os.path.join(OUTPUT_DIR, "weather_data_for_report.csv")
    df.to_csv(csv_path, index=False)
    return csv_path

def create_dashboard_for_report(df):
    """
    Creates a dashboard image to include inside the PDF report.
    """
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.plot(df["time"], df["temperature_C"], marker="o")
    plt.title("Temperature")
    plt.xticks(rotation=45)
    plt.grid(True)

    plt.subplot(2, 2, 2)
    plt.plot(df["time"], df["humidity_percent"], marker="o")
    plt.title("Humidity")
    plt.xticks(rotation=45)
    plt.grid(True)

    plt.subplot(2, 2, 3)
    plt.plot(df["time"], df["wind_speed_kmph"], marker="o")
    plt.title("Wind Speed")
    plt.xticks(rotation=45)
    plt.grid(True)

    plt.subplot(2, 2, 4)
    plt.bar(df["time"], df["precipitation_probability_percent"])
    plt.title("Rain Probability")
    plt.xticks(rotation=45)
    plt.grid(True)

    plt.tight_layout()
    image_path = os.path.join(OUTPUT_DIR, "report_dashboard.png")
    plt.savefig(image_path, dpi=300, bbox_inches="tight")
    plt.close()
    return image_path

def analyze_weather_data(csv_path):
    """
    Reads CSV and calculates summary statistics.
    """
    df = pd.read_csv(csv_path)
    df["time"] = pd.to_datetime(df["time"])

    summary = {
        "Total Records": len(df),
        "City": df["city"].iloc[0],
        "Average Temperature (°C)": round(df["temperature_C"].mean(), 2),
        "Maximum Temperature (°C)": round(df["temperature_C"].max(), 2),
        "Minimum Temperature (°C)": round(df["temperature_C"].min(), 2),
        "Average Humidity (%)": round(df["humidity_percent"].mean(), 2),
        "Average Wind Speed (km/h)": round(df["wind_speed_kmph"].mean(), 2),
        "Maximum Rain Probability (%)": round(df["precipitation_probability_percent"].max(), 2)
    }

    return df, summary

def generate_pdf_report(csv_path):
    """
    Generates the final formatted PDF report.
    """
    df, summary = analyze_weather_data(csv_path)
    image_path = create_dashboard_for_report(df)

    pdf_path = os.path.join(OUTPUT_DIR, "task2_automated_weather_report.pdf")

    doc = SimpleDocTemplate(pdf_path, pagesize=A4, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleStyle", parent=styles["Title"], fontSize=20, alignment=1, spaceAfter=15)
    heading_style = ParagraphStyle("HeadingStyle", parent=styles["Heading2"], fontSize=14, spaceBefore=12, spaceAfter=8)
    normal_style = styles["BodyText"]

    story = []
    story.append(Paragraph("CODTECH Python Internship", title_style))
    story.append(Paragraph("Task 2: Automated Report Generation", styles["Title"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph("<b>Student Name:</b> Eric Lalmuankima", normal_style))
    story.append(Paragraph("<b>Generated On:</b> " + datetime.now().strftime("%d %B %Y, %I:%M %p"), normal_style))
    story.append(Spacer(1, 12))

    story.append(Paragraph("1. Introduction", heading_style))
    story.append(Paragraph(
        "This report was generated automatically using Python. The program reads data from a CSV file, "
        "analyzes it, creates visualizations, and prepares a professional PDF report.",
        normal_style
    ))

    story.append(Paragraph("2. Summary Statistics", heading_style))
    table_data = [["Metric", "Value"]] + [[key, str(value)] for key, value in summary.items()]
    table = Table(table_data, colWidths=[3.2 * inch, 2.2 * inch])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ]))
    story.append(table)

    story.append(Paragraph("3. Data Visualization", heading_style))
    story.append(Paragraph("The dashboard below shows weather trends for the selected time period.", normal_style))
    story.append(Spacer(1, 8))
    story.append(Image(image_path, width=6.4 * inch, height=4.5 * inch))

    story.append(Paragraph("4. Conclusion", heading_style))
    story.append(Paragraph(
        "The task successfully demonstrates automated report generation using Python and ReportLab.",
        normal_style
    ))

    doc.build(story)
    return pdf_path

if __name__ == "__main__":
    csv_path = create_sample_weather_csv()
    pdf_path = generate_pdf_report(csv_path)

    print("Task 2 completed successfully.")
    print("PDF report saved at:", pdf_path)

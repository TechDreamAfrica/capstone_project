"""Gradio dashboard for Ghana student performance analytics."""

from pathlib import Path
import os
import tempfile

import gradio as gr
import pandas as pd
import plotly.express as px

from src.analytics import (
    add_analytics,
    progress_tracking,
    read_examination_file,
    subject_summary,
    validate_examination_data,
)
from src.assistant import TeacherAssistant
from src.curriculum import CurriculumStore, intervention_for_student
from src.reports import excel_report, student_pdf_report


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "synthetic_students.csv"
CURRICULUM_PATH = ROOT / "data" / "curriculum.json"

if DATA_PATH.exists():
    INITIAL_DATA = pd.read_csv(DATA_PATH)
else:
    from src.generate_synthetic_data import generate
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    INITIAL_DATA = generate()
    INITIAL_DATA.to_csv(DATA_PATH, index=False)

INITIAL_ANALYTICS = add_analytics(INITIAL_DATA)
CURRICULUM = (
    CurriculumStore.from_json(CURRICULUM_PATH)
    if CURRICULUM_PATH.exists()
    else CurriculumStore()
)
CURRICULUM.save(CURRICULUM_PATH)

state = {
    "valid": INITIAL_ANALYTICS,
    "review": pd.DataFrame(),
    "assistant": TeacherAssistant(INITIAL_ANALYTICS, CURRICULUM),
}


def upload_file(file):
    if file is None:
        return "Upload a CSV or XLSX file.", pd.DataFrame(), pd.DataFrame()
    try:
        raw = read_examination_file(file)
        valid, review, report = validate_examination_data(raw)
        if not valid.empty:
            valid = add_analytics(valid)
        state["valid"] = valid
        state["review"] = review
        state["assistant"].set_data(valid)
        message = (
            f"Valid records: {report['valid_count']} | Records requiring review: {report['review_count']}\n"
            + ("\n".join(report["issues"]) if report["issues"] else "No validation issues detected.")
        )
        return message, valid.head(100), review.head(100)
    except Exception as exc:
        return f"Upload failed: {exc}", pd.DataFrame(), pd.DataFrame()


def overview():
    df = state["valid"]
    if df.empty:
        return "0", "No result", "No result", "No result"
    return (
        str(len(df)),
        f"{df['Average_Score'].mean():.2f}",
        str(int((df["Performance_Category"] == "Excellent").sum())),
        str(int(df["Performance_Category"].isin(["Needs Improvement", "At Risk"]).sum())),
    )


def filter_analytics(class_name, subject, year, term):
    df = state["valid"]
    if df.empty:
        return pd.DataFrame(), px.bar(title="No validated records")
    filtered = df.copy()
    if class_name != "All":
        filtered = filtered[filtered["Class"] == class_name]
    if year != "All":
        filtered = filtered[filtered["Academic_Year"] == year]
    if term != "All":
        filtered = filtered[filtered["Term"] == term]
    summary = subject_summary(filtered)
    if subject != "All":
        summary = summary[summary["Subject"] == subject.replace("_", " ")]
    fig = px.bar(summary, x="Subject", y="Average", title="Subject averages")
    fig.update_yaxes(range=[0, 100])
    return filtered[[
        "Student_ID", "Student_Name", "Class", "Term", "Average_Score",
        "Performance_Category", "Strongest_Subject", "Weakest_Subject",
    ]].head(200), fig


def category_chart():
    df = state["valid"]
    if df.empty:
        return px.pie(title="No validated records")
    counts = df["Performance_Category"].value_counts().reset_index()
    counts.columns = ["Category", "Count"]
    return px.pie(counts, names="Category", values="Count", title="Performance categories")


def class_chart():
    df = state["valid"]
    if df.empty:
        return px.bar(title="No validated records")
    values = df.groupby("Class", dropna=True)["Average_Score"].mean().reset_index()
    return px.bar(values, x="Class", y="Average_Score", title="Class averages")


def learning_gaps():
    df = state["valid"]
    if df.empty:
        return pd.DataFrame()
    return df[[
        "Student_ID", "Student_Name", "Class", "Average_Score",
        "Weakest_Subject", "Weakest_Subject_Score",
        "Identified_Learning_Gap", "Performance_Category",
    ]]


def intervention_table():
    df = state["valid"]
    if df.empty:
        return pd.DataFrame()
    records = [intervention_for_student(r, CURRICULUM) for r in df.to_dict("records")]
    return pd.DataFrame(records).drop(columns=["curriculum_references"])


def progress_table():
    df = state["valid"]
    if df.empty:
        return pd.DataFrame()
    return progress_tracking(df)


def progress_chart():
    df = state["valid"]
    if df.empty or "Student_ID" not in df:
        return px.line(title="No validated records")
    term_order = {"Term 1": 1, "Term 2": 2, "Term 3": 3}
    plot_df = df.copy()
    plot_df["_Term_Order"] = plot_df["Term"].map(term_order)
    plot_df = plot_df.sort_values(["Student_ID", "_Term_Order"])
    return px.line(
        plot_df,
        x="Term",
        y="Average_Score",
        color="Student_Name",
        title="Student average by term",
    )


def retrieve_curriculum(question, class_name, subject):
    records = CURRICULUM.retrieve(question, "" if class_name == "All" else class_name,
                                  "" if subject == "All" else subject)
    if not records:
        return "No retrievable curriculum passage was found. No content has been fabricated."
    lines = []
    for r in records:
        lines.append(
            f"{r.get('class', '')} | {r.get('subject', '')}\n"
            f"Strand: {r.get('strand', '')}; Sub-strand: {r.get('sub_strand', '')}\n"
            f"Extracted/placeholder objective: {r.get('learning_objective', '')}\n"
            f"Source: {r.get('source_document', '')} {r.get('source_url', '')}\n"
            f"Provenance: {r.get('provenance_note', '')}"
        )
    return "\n\n".join(lines)


def chat_reply(message, history):
    answer = state["assistant"].answer(message)
    history = history or []
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})
    return history, ""


def generate_excel():
    df = state["valid"]
    if df.empty:
        return None
    path = Path(tempfile.gettempdir()) / "ghana_student_analytics.xlsx"
    return str(excel_report(df, path))


def generate_pdf(student_id):
    df = state["valid"]
    if df.empty:
        return None
    matches = df[df["Student_ID"].astype(str) == str(student_id)]
    if matches.empty:
        return None
    student = matches.iloc[0].to_dict()
    intervention = intervention_for_student(student, CURRICULUM)
    path = Path(tempfile.gettempdir()) / f"{student_id}_report.pdf"
    return str(student_pdf_report(student, intervention, path))


def model_evaluation():
    return pd.DataFrame([
        ["Upload validation", "Rule-based checks", "Run with valid/invalid test files", "Not a pre-existing claim"],
        ["Performance classification", "Rules and sklearn-ready models", "Accuracy/precision/recall/F1", "Synthetic data not evidence of predictive validity"],
        ["Gemma fine-tuning", "Not run until checkpoint and data are authorised", "Compare same questions before/after", "No fabricated evaluation result"],
        ["RAG", "Keyword/lexical local retrieval", "Source relevance and grounding", "Replace placeholder with verified GES documents"],
        ["Twi support", "Not claimed", "Manual English/Twi test set", "English support is implemented first"],
    ], columns=["Component", "Implementation", "Evaluation", "Limitation"])


classes = ["All"] + sorted(INITIAL_ANALYTICS["Class"].dropna().unique().tolist())
subjects = ["All", "Mathematics", "English", "Science", "Social_Studies", "ICT"]
years = ["All"] + sorted(INITIAL_ANALYTICS["Academic_Year"].dropna().unique().tolist())
terms = ["All"] + sorted(INITIAL_ANALYTICS["Term"].dropna().unique().tolist())

with gr.Blocks(title="Ghana Student Performance Analytics") as demo:
    gr.Markdown("# Ghana Student Performance Analytics")
    gr.Markdown("Synthetic demonstration data. AI recommendations require teacher review.")

    with gr.Tabs():
        with gr.Tab("Overview"):
            with gr.Row():
                total = gr.Textbox(label="Students", value=str(len(INITIAL_ANALYTICS)))
                average = gr.Textbox(label="Overall average", value=f"{INITIAL_ANALYTICS['Average_Score'].mean():.2f}")
                excellent = gr.Textbox(label="Excellent", value=str((INITIAL_ANALYTICS["Performance_Category"] == "Excellent").sum()))
                support = gr.Textbox(label="Need support", value=str(INITIAL_ANALYTICS["Performance_Category"].isin(["Needs Improvement", "At Risk"]).sum()))
            gr.Plot(category_chart())
            gr.Plot(class_chart())

        with gr.Tab("Upload and Validate"):
            file = gr.File(file_types=[".csv", ".xlsx"], label="Examination data")
            validation = gr.Textbox(label="Validation report", lines=8)
            valid_table = gr.Dataframe(label="Valid records")
            review_table = gr.Dataframe(label="Records requiring review")
            file.change(upload_file, file, [validation, valid_table, review_table])

        with gr.Tab("Performance"):
            with gr.Row():
                class_filter = gr.Dropdown(classes, value="All", label="Class")
                subject_filter = gr.Dropdown(subjects, value="All", label="Subject")
                year_filter = gr.Dropdown(years, value="All", label="Academic year")
                term_filter = gr.Dropdown(terms, value="All", label="Term")
            performance_table = gr.Dataframe()
            performance_chart = gr.Plot()
            for control in [class_filter, subject_filter, year_filter, term_filter]:
                control.change(filter_analytics, [class_filter, subject_filter, year_filter, term_filter],
                               [performance_table, performance_chart])
            demo.load(filter_analytics, [class_filter, subject_filter, year_filter, term_filter],
                      [performance_table, performance_chart])

        with gr.Tab("Learning Gaps"):
            gr.Dataframe(value=learning_gaps(), label="Student learning-gap evidence")

        with gr.Tab("Interventions"):
            gr.Dataframe(value=intervention_table(), label="Teacher-review intervention list")

        with gr.Tab("Assistant"):
            chatbot = gr.Chatbot(type="messages", height=420)
            message = gr.Textbox(label="Teacher question")
            send = gr.Button("Ask")
            send.click(chat_reply, [message, chatbot], [chatbot, message])
            message.submit(chat_reply, [message, chatbot], [chatbot, message])

        with gr.Tab("Curriculum"):
            with gr.Row():
                curriculum_question = gr.Textbox(label="Curriculum question")
                curriculum_class = gr.Dropdown(["All"] + classes[1:], value="All")
                curriculum_subject = gr.Dropdown(["All"] + subjects[1:], value="All")
            curriculum_output = gr.Textbox(label="Retrieved passages", lines=12)
            gr.Button("Search").click(retrieve_curriculum,
                                      [curriculum_question, curriculum_class, curriculum_subject],
                                      curriculum_output)

        with gr.Tab("Progress"):
            gr.Dataframe(value=progress_table(), label="Comparable-term progress")
            gr.Plot(progress_chart())

        with gr.Tab("Reports"):
            excel_button = gr.Button("Generate Excel report")
            excel_file = gr.File(label="Excel download")
            excel_button.click(generate_excel, outputs=excel_file)
            student_id = gr.Textbox(label="Student ID")
            pdf_button = gr.Button("Generate PDF report")
            pdf_file = gr.File(label="PDF download")
            pdf_button.click(generate_pdf, student_id, pdf_file)

        with gr.Tab("Evaluation"):
            gr.Dataframe(value=model_evaluation(), label="Evaluation status")


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")), share=False)

"""Grounded teacher assistant with optional Gemma generation."""

from __future__ import annotations

import os
import re
import pandas as pd

from .curriculum import CurriculumStore


class TeacherAssistant:
    def __init__(self, data: pd.DataFrame, curriculum: CurriculumStore | None = None):
        self.data = data
        self.curriculum = curriculum or CurriculumStore()
        self.model = None
        self.tokenizer = None
        self.model_id = os.getenv("GEMMA_MODEL_ID", "")
        self._try_load_model()

    def _try_load_model(self) -> None:
        if not self.model_id:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, token=os.getenv("HF_TOKEN") or True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                device_map="auto",
                torch_dtype=torch.bfloat16,
                token=os.getenv("HF_TOKEN") or True,
            )
        except Exception as exc:
            self.model = None
            self.model_error = str(exc)

    def set_data(self, data: pd.DataFrame) -> None:
        self.data = data

    def answer(self, question: str) -> str:
        question_low = question.lower()
        direct = self._direct_answer(question, question_low)
        if direct:
            return direct

        subject_match = self._subject_from_question(question_low)
        class_match = self._class_from_question(question_low)
        passages = self.curriculum.retrieve(question, class_match, subject_match)
        if passages:
            source_text = "\n".join(
                f"- {r.get('source_document', 'Unknown source')}: "
                f"{r.get('learning_objective', r.get('learning_indicator', 'No extracted text'))}"
                for r in passages
            )
            context = f"Retrieved curriculum context:\n{source_text}"
        else:
            context = "No verified or retrievable curriculum passage was found."

        if self.model is not None:
            prompt = (
                "You are a Ghana education teacher assistant. Use only the supplied context. "
                "Do not invent student scores or curriculum standards.\n\n"
                f"{context}\n\nTeacher question: {question}\nAnswer:"
            )
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            output = self.model.generate(**inputs, max_new_tokens=350, do_sample=False)
            return self.tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        return (
            "I could not verify this from the uploaded records or retrieved curriculum sources. "
            f"{context}"
        )

    def _class_from_question(self, question_low: str) -> str:
        match = re.search(r"(shs|jhs)\s*[123]", question_low)
        return match.group(0).upper().replace(" ", "") if match else ""

    def _subject_from_question(self, question_low: str) -> str:
        subjects = {
            "mathematics": "Mathematics",
            "math": "Mathematics",
            "english": "English",
            "science": "Science",
            "social studies": "Social_Studies",
            "ict": "ICT",
        }
        for key, value in subjects.items():
            if key in question_low:
                return value
        return ""

    def _direct_answer(self, question: str, question_low: str) -> str:
        if self.data is None or self.data.empty:
            return "No examination records are available. Upload and validate a dataset first."

        class_name = self._class_from_question(question_low)
        subject = self._subject_from_question(question_low)
        subject_col = subject if subject in self.data.columns else None
        filtered = self.data.copy()
        if class_name:
            filtered = filtered[filtered["Class"].str.lower() == class_name.lower()]
        if filtered.empty:
            return f"No records are available for {class_name or 'the requested class'}."

        if "below" in question_low and subject_col:
            match = re.search(r"(?:below|under)\s*(\d+)", question_low)
            threshold = int(match.group(1)) if match else 40
            rows = filtered[filtered[subject_col] < threshold]
            names = ", ".join(rows["Student_Name"].astype(str).tolist()) or "No students"
            return f"{names} {'are' if len(rows) != 1 else 'is'} below {threshold}% in {subject_col} for {class_name or 'the selected records'}."

        if "average" in question_low and subject_col:
            value = filtered[subject_col].mean()
            if pd.isna(value):
                return f"No {subject_col} average can be calculated for {class_name or 'the selected records'}."
            return f"The average {subject_col} score for {class_name or 'the selected records'} is {value:.2f}/100."

        if "lowest" in question_low and "subject" in question_low:
            subjects = [c for c in ["Mathematics", "English", "Science", "Social_Studies", "ICT"] if c in filtered]
            averages = {s: filtered[s].mean() for s in subjects}
            if not averages:
                return "No subject scores are available."
            lowest = min(averages, key=lambda s: averages[s])
            return f"{lowest.replace('_', ' ')} has the lowest average at {averages[lowest]:.2f}/100 for {class_name or 'the selected records'}."

        if "top" in question_low and re.search(r"five|5", question_low):
            scored = filtered.copy()
            scored["Average"] = scored[["Mathematics", "English", "Science", "Social_Studies", "ICT"]].mean(axis=1)
            top = scored.nlargest(5, "Average")
            summary = "; ".join(f"{r.Student_Name}: {r.Average:.2f}" for r in top.itertuples())
            return f"Top five students: {summary}."

        if "subject" in question_low and "strongest" in question_low:
            return "Subject rankings require direct classroom evidence. Use the Subject Analysis tab for score averages."

        if "average" in question_low:
            score_cols = [c for c in ["Mathematics", "English", "Science", "Social_Studies", "ICT"] if c in filtered]
            value = filtered[score_cols].mean().mean() if score_cols else float("nan")
            if pd.isna(value):
                return "No average can be calculated from the available records."
            return f"The overall subject-average for {class_name or 'the selected records'} is {value:.2f}/100."

        return ""

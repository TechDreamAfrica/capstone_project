import pandas as pd

from src.assistant import TeacherAssistant
from src.curriculum import CurriculumStore


def test_direct_chat_query_uses_pandas_records():
    frame = pd.DataFrame([{
        "Student_ID": "TEST-1",
        "Student_Name": "Ama Mensah",
        "Class": "JHS2",
        "Mathematics": 35,
        "English": 60,
        "Science": 55,
        "Social_Studies": 58,
        "ICT": 65,
    }])
    assistant = TeacherAssistant(frame, CurriculumStore())
    answer = assistant.answer("Which students scored below 40% in Mathematics?")
    assert "Ama Mensah" in answer
    assert "40%" in answer


def test_missing_curriculum_data_does_not_fabricate_result():
    assistant = TeacherAssistant(pd.DataFrame(), CurriculumStore())
    answer = assistant.answer("What curriculum objective covers this topic?")
    assert "No examination records" in answer

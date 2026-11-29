import pandas as pd

from src.analytics import add_analytics, classify_score, validate_examination_data


def valid_row():
    return {
        "Student_ID": "TEST-001",
        "Student_Name": "Test Student",
        "Gender": "Female",
        "Class": "JHS 2",
        "Academic_Year": "2026/2027",
        "Term": "Term 1",
        "Examination_Type": "End-of-Term",
        "Mathematics": 65,
        "English": 75,
        "Science": 55,
        "Social_Studies": 60,
        "ICT": 70,
    }


def test_classify_score_categories():
    assert classify_score(85) == "Excellent"
    assert classify_score(72) == "Very Good"
    assert classify_score(62) == "Good"
    assert classify_score(55) == "Satisfactory"
    assert classify_score(42) == "Needs Improvement"
    assert classify_score(30) == "At Risk"


def test_valid_and_invalid_data_are_separated():
    valid = valid_row()
    invalid = valid_row()
    invalid["Student_ID"] = "TEST-002"
    invalid["Student_Name"] = "Invalid Score Student"
    invalid["Mathematics"] = 120
    frame = pd.DataFrame([valid, invalid])
    clean, review, report = validate_examination_data(frame)
    assert len(clean) == 1
    assert len(review) == 1
    assert report["invalid_scores"] == 1


def test_missing_scores_do_not_become_zero():
    row = valid_row()
    row["Science"] = None
    frame = pd.DataFrame([row])
    clean, review, report = validate_examination_data(frame)
    assert len(clean) == 0
    assert len(review) == 1
    assert report["missing_subject_scores"] == 1


def test_analytics_calculates_average_and_learning_gap():
    frame = pd.DataFrame([valid_row()])
    result = add_analytics(frame)
    assert result.iloc[0]["Average_Score"] == 65.0
    assert "Weakest_Subject" in result.columns
    assert "diagnostic topic assessment" in result.iloc[0]["Identified_Learning_Gap"]

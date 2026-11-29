"""Generate clearly marked synthetic Ghanaian school examination records."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate(seed: int = 2026, count: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ghana_first_names = [
        "Ama", "Akosua", "Abena", "Afia", "Esi", "Adwoa",
        "Kwame", "Kofi", "Yaw", "Kojo", "Kweku", "Kwesi",
    ]
    ghana_last_names = [
        "Mensah", "Owusu", "Boateng", "Asante", "Ofori", "Amoah",
        "Acheampong", "Addo", "Tetteh", "Sarpong", "Darko", "Badu",
    ]
    classes = ["JHS 1", "JHS 2", "JHS 3", "SHS 1", "SHS 2", "SHS 3"]
    terms = ["Term 1", "Term 2", "Term 3"]
    rows = []

    for i in range(1, count + 1):
        name = f"{rng.choice(ghana_first_names)} {rng.choice(ghana_last_names)}"
        gender = rng.choice(["Female", "Male"])
        school_class = classes[(i - 1) // 10]
        ability = rng.normal(62, 13)
        mathematics = int(np.clip(rng.normal(ability - 3, 11), 18, 98))
        english = int(np.clip(rng.normal(ability + 2, 10), 20, 99))
        science = int(np.clip(rng.normal(ability, 11), 19, 98))
        social_studies = int(np.clip(rng.normal(ability - 1, 9), 22, 97))
        ict = int(np.clip(rng.normal(ability + 4, 10), 25, 99))
        term = terms[(i - 1) % 3]

        rows.append({
            "Student_ID": f"SYN-{i:04d}",
            "Student_Name": name,
            "Gender": gender,
            "Class": school_class,
            "Academic_Year": "2026/2027",
            "Term": term,
            "Examination_Type": "End-of-Term",
            "Mathematics": mathematics,
            "English": english,
            "Science": science,
            "Social_Studies": social_studies,
            "ICT": ict,
            "Data_Status": "Synthetic/Simulated",
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    generate().to_csv(data_dir / "synthetic_students.csv", index=False)
    print(data_dir / "synthetic_students.csv")

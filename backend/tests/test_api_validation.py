from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.services.resume_parser import (
    extract_email,
    extract_phone,
    parse_experience,
    parse_skills,
)


client = TestClient(app)

FIXTURES_DIR = Path(__file__).parent / "test_documents"


def test_extract_email_from_real_resume_and_standard_addresses():
    assert (
        extract_email("Contact: nwokeochankeonyediriya@gmail.com")
        == "nwokeochankeonyediriya@gmail.com"
    )
    assert (
        extract_email("Contact: Jane.Doe+jobs@example.co.uk")
        == "Jane.Doe+jobs@example.co.uk"
    )
    assert extract_email("No email address here") is None


def test_extract_international_and_standard_phone_numbers():
    assert extract_phone("Phone: +234 807 663 5512") == "+234 807 663 5512"
    assert extract_phone("Phone: +1 (415) 555-2671") == "+1 (415) 555-2671"
    assert extract_phone("Phone: 202-555-0143") == "202-555-0143"
    assert extract_phone("Reference number: 1234567") is None


def test_experience_description_stops_at_repeated_cv_footer():
    footer = "Nkeonyediriya Nwokeocha | AI/ML Internship CV"

    experience = parse_experience(
        [
            "Atlantic International University",
            "Admission Counselor | December 2022 - August 2023",
            "• Guided prospective students through admission requirements.",
            footer,
        ]
    )

    assert len(experience) == 1
    assert footer not in (experience[0].description or "")


def test_parse_skills_removes_categories_and_reconstructs_wrapped_skill():
    skills = parse_skills(
        [
            "AI & Machine Learning: AI Model Evaluation \ufffd AI Data Annotation "
            "\ufffd AI Response Evaluation \ufffd Prompt Engineering \ufffd",
            "Model Quality Assurance \ufffd Machine Learning \ufffd Natural "
            "Language Processing \ufffd Language/Dialect Identification",
            "Data & Development: Python \ufffd SQL \ufffd Data Analysis "
            "\ufffd Data Cleaning \ufffd Model Evaluation \ufffd API Development \ufffd",
            "Git/GitHub \ufffd Retrieval-Augmented Generation (RAG)",
            "Professional: Critical Thinking \ufffd Attention to Detail "
            "\ufffd Quality Assurance \ufffd Research \ufffd Structured Evaluation "
            "\ufffd Technical",
            "Documentation",
        ]
    )

    assert skills == [
        "AI Model Evaluation",
        "AI Data Annotation",
        "AI Response Evaluation",
        "Prompt Engineering",
        "Model Quality Assurance",
        "Machine Learning",
        "Natural Language Processing",
        "Language/Dialect Identification",
        "Python",
        "SQL",
        "Data Analysis",
        "Data Cleaning",
        "Model Evaluation",
        "API Development",
        "Git/GitHub",
        "Retrieval-Augmented Generation (RAG)",
        "Critical Thinking",
        "Attention to Detail",
        "Quality Assurance",
        "Research",
        "Structured Evaluation",
        "Technical Documentation",
    ]


def test_parse_skills_does_not_merge_unrelated_adjacent_skills():
    assert parse_skills(["Python", "Communication"]) == [
        "Python",
        "Communication",
    ]


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_candidate_job_analysis():
    response = client.post(
        "/api/v1/analysis/candidate-job",
        json={
            "resume_text": """
            Jane Doe
            Full Stack Software Developer

            Professional Summary
            Full Stack Developer with 5 years of experience building web applications.

            Technical Skills
            Python, FastAPI, PostgreSQL, React, TypeScript, Docker, Git.

            Experience
            Software Developer — Tech Solutions
            Developed REST APIs and production web applications using Python and FastAPI.
            """,
            "job_description": """
            Job Title: Backend Developer
            Location: Remote

            Required Skills:
            Python, FastAPI, PostgreSQL

            Preferred Skills:
            Docker, Cloud Deployment, Git

            Requirements:
            At least 2 years of experience

            Responsibilities:
            - Build APIs
            - Maintain databases
            - Troubleshoot backend issues
            """,
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert "candidate_profile" in result
    assert "job_profile" in result
    assert "suitability" in result
    assert result["suitability"]["feature_count"] == 100019


def test_pdf_document_extraction():
    pdf_path = FIXTURES_DIR / "sample_resume.pdf"

    with pdf_path.open("rb") as file:
        response = client.post(
            "/api/v1/documents/extract",
            files={
                "file": (
                    "sample_resume.pdf",
                    file,
                    "application/pdf",
                )
            },
        )

    assert response.status_code == 200
    assert response.json()["file_type"] == "pdf"
    assert response.json()["extracted_text"].strip()


def test_docx_document_extraction():
    docx_path = FIXTURES_DIR / "sample_resume.docx"

    with docx_path.open("rb") as file:
        response = client.post(
            "/api/v1/documents/extract",
            files={
                "file": (
                    "sample_resume.docx",
                    file,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )

    assert response.status_code == 200
    assert response.json()["file_type"] == "docx"
    assert response.json()["extracted_text"].strip()


def test_unsupported_file_type():
    response = client.post(
        "/api/v1/documents/extract",
        files={
            "file": (
                "malicious.exe",
                BytesIO(b"Unsupported file content"),
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_empty_document():
    response = client.post(
        "/api/v1/documents/extract",
        files={
            "file": (
                "empty.pdf",
                BytesIO(b""),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is empty."


def test_empty_resume_text():
    response = client.post(
        "/api/v1/resumes/parse",
        params={"resume_text": ""},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Resume text cannot be empty."


def test_empty_job_description():
    response = client.post(
        "/api/v1/job-descriptions/parse",
        json={"text": ""},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Job description text cannot be empty."


def test_malformed_analysis_request():
    response = client.post(
        "/api/v1/analysis/candidate-job",
        json={"resume_text": "Jane Doe — Python Developer"},
    )

    assert response.status_code == 422

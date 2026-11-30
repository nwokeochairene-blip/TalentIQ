from io import BytesIO
from pathlib import Path

import pandas as pd
from pypdf import PdfWriter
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


def test_rank_candidates_endpoint_maps_ranking_results(monkeypatch):
    job_description = "Backend Developer requiring Python and FastAPI"
    candidates = [
        {
            "candidate_id": "candidate-1",
            "resume_text": "Jane Doe, Python and FastAPI developer",
        },
        {
            "candidate_id": "candidate-2",
            "resume_text": "John Smith, backend engineer",
        },
    ]
    ranking_calls = []
    ranked_rows = pd.DataFrame(
        [
            {
                "rank": 1,
                "candidate_id": "candidate-1",
                "predicted_class": "Good Fit",
                "prob_good_fit": 0.8,
                "prob_potential_fit": 0.15,
                "prob_no_fit": 0.05,
                "expected_relevance": 1.75,
                "semantic_cosine_similarity": 0.91,
                "semantic_euclidean_distance": 0.3,
            },
            {
                "rank": 2,
                "candidate_id": "candidate-2",
                "predicted_class": "Potential Fit",
                "prob_good_fit": 0.2,
                "prob_potential_fit": 0.6,
                "prob_no_fit": 0.2,
                "expected_relevance": 1.0,
                "semantic_cosine_similarity": 0.72,
                "semantic_euclidean_distance": 0.7,
            },
        ]
    )

    def fake_rank_candidates_for_job(job_description, candidates):
        ranking_calls.append((job_description, candidates))
        return ranked_rows

    monkeypatch.setattr(
        "app.api.routes.ranking.rank_candidates_for_job",
        fake_rank_candidates_for_job,
    )

    response = client.post(
        "/api/v1/ranking/candidates",
        json={
            "job_description": job_description,
            "candidates": candidates,
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["candidate_count"] == 2
    assert result["ranking_strategy"] == "2*P(Good Fit) + P(Potential Fit)"
    assert result["results"] == [
        {
            "rank": 1,
            "candidate_id": "candidate-1",
            "predicted_class": "Good Fit",
            "good_fit_probability": 0.8,
            "potential_fit_probability": 0.15,
            "no_fit_probability": 0.05,
            "expected_relevance": 1.75,
            "cosine_similarity": 0.91,
            "embedding_euclidean_distance": 0.3,
        },
        {
            "rank": 2,
            "candidate_id": "candidate-2",
            "predicted_class": "Potential Fit",
            "good_fit_probability": 0.2,
            "potential_fit_probability": 0.6,
            "no_fit_probability": 0.2,
            "expected_relevance": 1.0,
            "cosine_similarity": 0.72,
            "embedding_euclidean_distance": 0.7,
        },
    ]
    assert ranking_calls == [(job_description, candidates)]


def test_rank_candidates_rejects_invalid_request(monkeypatch):
    ranking_calls = []

    def fake_rank_candidates_for_job(job_description, candidates):
        ranking_calls.append((job_description, candidates))
        return pd.DataFrame()

    monkeypatch.setattr(
        "app.api.routes.ranking.rank_candidates_for_job",
        fake_rank_candidates_for_job,
    )

    response = client.post(
        "/api/v1/ranking/candidates",
        json={
            "job_description": "Backend Developer",
            "candidates": [],
        },
    )

    assert response.status_code == 422
    assert ranking_calls == []


def test_rank_candidates_maps_value_error_to_400(monkeypatch):
    error_message = "No candidates available for ranking."

    def fake_rank_candidates_for_job(job_description, candidates):
        raise ValueError(error_message)

    monkeypatch.setattr(
        "app.api.routes.ranking.rank_candidates_for_job",
        fake_rank_candidates_for_job,
    )

    response = client.post(
        "/api/v1/ranking/candidates",
        json={
            "job_description": "Backend Developer",
            "candidates": [
                {
                    "candidate_id": "candidate-1",
                    "resume_text": "Jane Doe, Python developer",
                }
            ],
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == error_message


def test_rank_candidates_maps_unexpected_error_to_500(monkeypatch):
    job_description = "Backend Developer requiring Python"
    candidates = [
        {
            "candidate_id": "candidate-1",
            "resume_text": "Jane Doe, Python developer",
        }
    ]
    ranking_calls = []

    def fake_rank_candidates_for_job(job_description, candidates):
        ranking_calls.append((job_description, candidates))
        raise RuntimeError("internal ranking failure")

    monkeypatch.setattr(
        "app.api.routes.ranking.rank_candidates_for_job",
        fake_rank_candidates_for_job,
    )

    response = client.post(
        "/api/v1/ranking/candidates",
        json={
            "job_description": job_description,
            "candidates": candidates,
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Candidate ranking failed."
    assert "internal ranking failure" not in response.text
    assert ranking_calls == [(job_description, candidates)]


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


def test_candidate_job_analysis_maps_full_response_deterministically(monkeypatch):
    resume_text = """Jane Doe
Email: jane.doe@example.com
Phone: +1 (415) 555-2671
Location: San Francisco, CA

Professional Summary
Backend developer with 5 years of experience building APIs.

Technical Skills
Python, FastAPI, PostgreSQL
"""
    job_description = """Job Title: Backend Developer
Location: Remote
At least 3 years of experience

Required Skills:
Python, FastAPI, PostgreSQL

Preferred Skills:
Docker, AWS

Responsibilities:
- Build backend APIs
- Maintain database integrations
"""
    inference_calls = []
    inference_result = {
        "predicted_class": "Good Fit",
        "probabilities": {
            "Good Fit": 0.8,
            "No Fit": 0.05,
            "Potential Fit": 0.15,
        },
        "expected_relevance": 1.75,
        "semantic_features": {
            "cosine_similarity": 0.91,
            "embedding_euclidean_distance": 0.3,
        },
        "feature_count": 100019,
    }

    def fake_predict_candidate_job_fit(resume_text, job_description):
        inference_calls.append((resume_text, job_description))
        return inference_result

    monkeypatch.setattr(
        "app.services.analysis_service.predict_candidate_job_fit",
        fake_predict_candidate_job_fit,
    )

    response = client.post(
        "/api/v1/analysis/candidate-job",
        json={
            "resume_text": resume_text,
            "job_description": job_description,
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "candidate_profile": {
            "name": "Jane Doe",
            "email": "jane.doe@example.com",
            "phone": "+1 (415) 555-2671",
            "location": None,
            "summary": (
                "Backend developer with 5 years of experience "
                "building APIs."
            ),
            "skills": ["Python", "FastAPI", "PostgreSQL"],
            "experience": [],
            "education": [],
            "certifications": [],
            "projects": [],
        },
        "job_profile": {
            "job_title": "Backend Developer",
            "required_skills": ["Python", "FastAPI", "PostgreSQL"],
            "preferred_skills": ["Docker", "AWS"],
            "required_experience_years": 3.0,
            "responsibilities": [
                "Build backend APIs",
                "Maintain database integrations",
            ],
            "location": "Remote",
        },
        "suitability": {
            "predicted_class": "Good Fit",
            "probabilities": {
                "good_fit": 0.8,
                "no_fit": 0.05,
                "potential_fit": 0.15,
            },
            "expected_relevance": 1.75,
            "semantic_features": {
                "cosine_similarity": 0.91,
                "embedding_euclidean_distance": 0.3,
            },
            "feature_count": 100019,
        },
    }
    assert inference_calls == [(resume_text, job_description)]


def test_candidate_job_analysis_maps_inference_value_error_to_400(
    monkeypatch,
):
    resume_text = """Jane Doe
Email: jane.doe@example.com

Professional Summary
Backend developer with 5 years of experience building APIs.

Technical Skills
Python, FastAPI, PostgreSQL
"""
    job_description = """Job Title: Backend Developer
Location: Remote
At least 3 years of experience

Required Skills:
Python, FastAPI, PostgreSQL

Preferred Skills:
Docker, AWS

Responsibilities:
- Build backend APIs
- Maintain database integrations
"""
    error_message = "Candidate-job inference unavailable."
    inference_calls = []

    def fake_predict_candidate_job_fit(resume_text, job_description):
        inference_calls.append((resume_text, job_description))
        raise ValueError(error_message)

    monkeypatch.setattr(
        "app.services.analysis_service.predict_candidate_job_fit",
        fake_predict_candidate_job_fit,
    )

    response = client.post(
        "/api/v1/analysis/candidate-job",
        json={
            "resume_text": resume_text,
            "job_description": job_description,
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == error_message
    assert inference_calls == [(resume_text, job_description)]


def test_candidate_job_analysis_maps_unexpected_error_to_500(monkeypatch):
    resume_text = """Jane Doe
Email: jane.doe@example.com

Professional Summary
Backend developer with 5 years of experience building APIs.

Technical Skills
Python, FastAPI, PostgreSQL
"""
    job_description = """Job Title: Backend Developer
Location: Remote
At least 3 years of experience

Required Skills:
Python, FastAPI, PostgreSQL

Preferred Skills:
Docker, AWS

Responsibilities:
- Build backend APIs
- Maintain database integrations
"""
    inference_calls = []

    def fake_predict_candidate_job_fit(resume_text, job_description):
        inference_calls.append((resume_text, job_description))
        raise RuntimeError("internal analysis failure")

    monkeypatch.setattr(
        "app.services.analysis_service.predict_candidate_job_fit",
        fake_predict_candidate_job_fit,
    )

    response = client.post(
        "/api/v1/analysis/candidate-job",
        json={
            "resume_text": resume_text,
            "job_description": job_description,
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Candidate-job analysis failed."
    assert "internal analysis failure" not in response.text
    assert inference_calls == [(resume_text, job_description)]


def test_candidate_job_analysis_maps_inference_engine_value_error_to_500(
    monkeypatch,
):
    resume_text = """Jane Doe
Email: jane.doe@example.com

Professional Summary
Backend developer with 5 years of experience building APIs.

Technical Skills
Python, FastAPI, PostgreSQL
"""
    job_description = """Job Title: Backend Developer
Location: Remote
At least 3 years of experience

Required Skills:
Python, FastAPI, PostgreSQL

Responsibilities:
- Build backend APIs
- Maintain database integrations
"""
    engine_calls = []

    def fake_get_inference_engine():
        engine_calls.append(True)
        raise ValueError("classifier feature configuration mismatch")

    monkeypatch.setattr(
        "app.services.inference_service.get_inference_engine",
        fake_get_inference_engine,
    )

    response = client.post(
        "/api/v1/analysis/candidate-job",
        json={
            "resume_text": resume_text,
            "job_description": job_description,
        },
    )

    assert engine_calls == [True]
    assert response.status_code == 500
    assert response.json()["detail"] == "Candidate-job analysis failed."
    assert "classifier feature configuration mismatch" not in response.text


def test_standalone_suitability_prediction_maps_inference_result(monkeypatch):
    resume_text = "Jane Doe, Python developer"
    job_description = "Backend Developer requiring Python"
    inference_calls = []
    inference_result = {
        "predicted_class": "Good Fit",
        "probabilities": {
            "Good Fit": 0.7,
            "No Fit": 0.1,
            "Potential Fit": 0.2,
        },
        "expected_relevance": 1.6,
        "semantic_features": {
            "cosine_similarity": 0.85,
            "embedding_euclidean_distance": 0.4,
        },
        "feature_count": 100019,
    }

    def fake_predict_candidate_job_fit(resume_text, job_description):
        inference_calls.append((resume_text, job_description))
        return inference_result

    monkeypatch.setattr(
        "app.api.routes.suitability.predict_candidate_job_fit",
        fake_predict_candidate_job_fit,
    )

    response = client.post(
        "/api/v1/suitability/predict",
        json={
            "resume_text": resume_text,
            "job_description": job_description,
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["predicted_class"] == "Good Fit"
    assert result["probabilities"] == {
        "good_fit": 0.7,
        "no_fit": 0.1,
        "potential_fit": 0.2,
    }
    assert result["expected_relevance"] == 1.6
    assert result["semantic_features"] == {
        "cosine_similarity": 0.85,
        "embedding_euclidean_distance": 0.4,
    }
    assert result["feature_count"] == 100019
    assert inference_calls == [(resume_text, job_description)]


def test_standalone_suitability_prediction_maps_value_error_to_400(
    monkeypatch,
):
    resume_text = "Jane Doe, Python developer"
    job_description = "Backend Developer requiring Python"
    error_message = "Suitability inference unavailable."
    inference_calls = []

    def fake_predict_candidate_job_fit(resume_text, job_description):
        inference_calls.append((resume_text, job_description))
        raise ValueError(error_message)

    monkeypatch.setattr(
        "app.api.routes.suitability.predict_candidate_job_fit",
        fake_predict_candidate_job_fit,
    )

    response = client.post(
        "/api/v1/suitability/predict",
        json={
            "resume_text": resume_text,
            "job_description": job_description,
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == error_message
    assert inference_calls == [(resume_text, job_description)]


def test_standalone_suitability_prediction_maps_unexpected_error_to_500(
    monkeypatch,
):
    resume_text = "Jane Doe, Python developer"
    job_description = "Backend Developer requiring Python"
    inference_calls = []

    def fake_predict_candidate_job_fit(resume_text, job_description):
        inference_calls.append((resume_text, job_description))
        raise RuntimeError("internal inference failure")

    monkeypatch.setattr(
        "app.api.routes.suitability.predict_candidate_job_fit",
        fake_predict_candidate_job_fit,
    )

    response = client.post(
        "/api/v1/suitability/predict",
        json={
            "resume_text": resume_text,
            "job_description": job_description,
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Suitability inference failed."
    assert "internal inference failure" not in response.text
    assert inference_calls == [(resume_text, job_description)]


def test_pdf_extraction_to_resume_parse_and_candidate_job_analysis(monkeypatch):
    inference_calls = []

    def fake_predict_candidate_job_fit(resume_text, job_description):
        inference_calls.append((resume_text, job_description))
        return {
            "predicted_class": "Potential Fit",
            "probabilities": {
                "Good Fit": 0.2,
                "No Fit": 0.3,
                "Potential Fit": 0.5,
            },
            "expected_relevance": 0.9,
            "semantic_features": {
                "cosine_similarity": 0.4,
                "embedding_euclidean_distance": 0.7,
            },
            "feature_count": 100019,
        }

    monkeypatch.setattr(
        "app.services.analysis_service.predict_candidate_job_fit",
        fake_predict_candidate_job_fit,
    )

    pdf_path = FIXTURES_DIR / "sample_resume.pdf"

    with pdf_path.open("rb") as file:
        extraction_response = client.post(
            "/api/v1/documents/extract",
            files={
                "file": (
                    "sample_resume.pdf",
                    file,
                    "application/pdf",
                )
            },
        )

    assert extraction_response.status_code == 200
    extracted_text = extraction_response.json()["extracted_text"]
    assert extracted_text

    parse_response = client.post(
        "/api/v1/resumes/parse",
        params={"resume_text": extracted_text},
    )

    assert parse_response.status_code == 200
    parsed_profile = parse_response.json()
    assert parsed_profile["name"] == "Jane Doe"
    assert (
        parsed_profile["summary"]
        == "Full Stack Developer with 5 years of experience building web applications."
    )
    assert {"Python", "FastAPI", "PostgreSQL"}.issubset(
        parsed_profile["skills"]
    )
    assert parsed_profile["experience"] == []

    job_description = """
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
            """
    analysis_response = client.post(
        "/api/v1/analysis/candidate-job",
        json={
            "resume_text": extracted_text,
            "job_description": job_description,
        },
    )

    assert analysis_response.status_code == 200
    result = analysis_response.json()
    assert "candidate_profile" in result
    assert "job_profile" in result
    assert "suitability" in result
    assert result["candidate_profile"]["name"] == "Jane Doe"
    assert result["candidate_profile"]["skills"] == parsed_profile["skills"]
    assert result["candidate_profile"]["experience"] == []
    assert result["job_profile"]["job_title"] == "Backend Developer"
    assert result["suitability"]["predicted_class"] in {
        "Good Fit",
        "No Fit",
        "Potential Fit",
    }
    assert result["suitability"]["feature_count"] == 100019
    assert inference_calls == [(extracted_text, job_description)]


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


def test_document_extract_rejects_corrupt_pdf():
    response = client.post(
        "/api/v1/documents/extract",
        files={
            "file": (
                "corrupt.pdf",
                BytesIO(b"This is not a valid PDF document."),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail.startswith("Unable to extract text from PDF: ")
    assert detail.endswith(".pdf")


def test_document_extract_rejects_blank_pdf():
    blank_pdf = BytesIO()
    pdf_writer = PdfWriter()
    pdf_writer.add_blank_page(width=72, height=72)
    pdf_writer.write(blank_pdf)
    blank_pdf.seek(0)

    response = client.post(
        "/api/v1/documents/extract",
        files={
            "file": (
                "blank.pdf",
                blank_pdf,
                "application/pdf",
            )
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "No text could be extracted from the document."
    )


def test_document_extract_maps_unexpected_error_to_500(monkeypatch):
    uploaded_pdf = BytesIO()
    pdf_writer = PdfWriter()
    pdf_writer.add_blank_page(width=72, height=72)
    pdf_writer.write(uploaded_pdf)
    uploaded_pdf.seek(0)
    extraction_paths = []

    def fake_extract_text(file_path):
        extraction_paths.append(Path(file_path))
        raise RuntimeError("internal document extraction failure")

    monkeypatch.setattr(
        "app.api.routes.documents.extract_text",
        fake_extract_text,
    )

    response = client.post(
        "/api/v1/documents/extract",
        files={
            "file": (
                "unexpected-error.pdf",
                uploaded_pdf,
                "application/pdf",
            )
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Document extraction failed."
    assert "internal document extraction failure" not in response.text
    assert len(extraction_paths) == 1
    assert not extraction_paths[0].exists()


def test_empty_resume_text():
    response = client.post(
        "/api/v1/resumes/parse",
        params={"resume_text": ""},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Resume text cannot be empty."


def test_resume_parse_maps_unexpected_error_to_500(monkeypatch):
    resume_text = "Jane Doe, Python developer with five years of experience."
    parser_calls = []

    def fake_parse_resume_text(received_resume_text):
        parser_calls.append(received_resume_text)
        raise RuntimeError("internal resume parsing failure")

    monkeypatch.setattr(
        "app.api.routes.resumes.parse_resume_text",
        fake_parse_resume_text,
    )

    response = client.post(
        "/api/v1/resumes/parse",
        params={"resume_text": resume_text},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Resume parsing failed."
    assert "internal resume parsing failure" not in response.text
    assert parser_calls == [resume_text]


def test_empty_job_description():
    response = client.post(
        "/api/v1/job-descriptions/parse",
        json={"text": ""},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Job description text cannot be empty."


def test_job_description_parse_endpoint_maps_full_response():
    response = client.post(
        "/api/v1/job-descriptions/parse",
        json={
            "text": """
            Job Title: Backend Developer
            Location: Remote
            At least 3 years of experience

            Required Skills:
            Python, FastAPI, PostgreSQL, REST APIs

            Preferred Skills:
            Docker, AWS, Kubernetes

            Responsibilities:
            - Build and maintain backend APIs
            - Design reliable database integrations
            - Collaborate with product and engineering teams
            """
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "job_title": "Backend Developer",
        "location": "Remote",
        "required_skills": [
            "Python",
            "FastAPI",
            "PostgreSQL",
            "REST APIs",
        ],
        "preferred_skills": [
            "Docker",
            "AWS",
            "Kubernetes",
        ],
        "required_experience_years": 3.0,
        "responsibilities": [
            "Build and maintain backend APIs",
            "Design reliable database integrations",
            "Collaborate with product and engineering teams",
        ],
    }


def test_malformed_analysis_request():
    response = client.post(
        "/api/v1/analysis/candidate-job",
        json={"resume_text": "Jane Doe — Python Developer"},
    )

    assert response.status_code == 422

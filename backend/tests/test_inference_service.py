import pytest

from app.services import inference_service


def test_predict_candidate_job_fit_forwards_inputs_to_engine(monkeypatch):
    resume_text = "Jane Doe, Python and FastAPI developer"
    job_description = "Backend Developer requiring Python and FastAPI"
    expected_result = {"predicted_class": "Good Fit", "score": 0.9}

    class FakeEngine:
        def __init__(self):
            self.calls = []

        def predict(self, resume_text, job_description):
            self.calls.append((resume_text, job_description))
            return expected_result

    fake_engine = FakeEngine()
    engine_calls = []

    def fake_get_inference_engine():
        engine_calls.append(True)
        return fake_engine

    monkeypatch.setattr(
        inference_service,
        "get_inference_engine",
        fake_get_inference_engine,
    )

    result = inference_service.predict_candidate_job_fit(
        resume_text=resume_text,
        job_description=job_description,
    )

    assert engine_calls == [True]
    assert fake_engine.calls == [(resume_text, job_description)]
    assert result is expected_result


def test_predict_candidate_job_fit_rejects_empty_resume_text(monkeypatch):
    engine_calls = []

    def fake_get_inference_engine():
        engine_calls.append(True)
        raise AssertionError("Inference engine should not be requested.")

    monkeypatch.setattr(
        inference_service,
        "get_inference_engine",
        fake_get_inference_engine,
    )

    with pytest.raises(
        ValueError,
        match="^resume_text cannot be empty\\.$",
    ):
        inference_service.predict_candidate_job_fit(
            resume_text="",
            job_description="Backend Developer",
        )

    assert engine_calls == []


def test_predict_candidate_job_fit_rejects_empty_job_description(monkeypatch):
    engine_calls = []

    def fake_get_inference_engine():
        engine_calls.append(True)
        raise AssertionError("Inference engine should not be requested.")

    monkeypatch.setattr(
        inference_service,
        "get_inference_engine",
        fake_get_inference_engine,
    )

    with pytest.raises(
        ValueError,
        match="^job_description cannot be empty\\.$",
    ):
        inference_service.predict_candidate_job_fit(
            resume_text="Jane Doe, Python developer",
            job_description="",
        )

    assert engine_calls == []


def test_rank_candidates_for_job_forwards_candidates_to_engine(monkeypatch):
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
    expected_result = [{"candidate_id": "candidate-1", "rank": 1}]

    class FakeEngine:
        def __init__(self):
            self.calls = []

        def rank_candidates(self, job_description, candidates):
            self.calls.append((job_description, candidates))
            return expected_result

    fake_engine = FakeEngine()
    engine_calls = []

    def fake_get_inference_engine():
        engine_calls.append(True)
        return fake_engine

    monkeypatch.setattr(
        inference_service,
        "get_inference_engine",
        fake_get_inference_engine,
    )

    result = inference_service.rank_candidates_for_job(
        job_description=job_description,
        candidates=candidates,
    )

    assert engine_calls == [True]
    assert fake_engine.calls == [
        (
            job_description,
            [
                {
                    "candidate_id": "candidate-1",
                    "resume": "Jane Doe, Python and FastAPI developer",
                },
                {
                    "candidate_id": "candidate-2",
                    "resume": "John Smith, backend engineer",
                },
            ],
        )
    ]
    assert result is expected_result


def test_rank_candidates_for_job_rejects_empty_job_description(monkeypatch):
    engine_calls = []

    def fake_get_inference_engine():
        engine_calls.append(True)
        raise AssertionError("Inference engine should not be requested.")

    monkeypatch.setattr(
        inference_service,
        "get_inference_engine",
        fake_get_inference_engine,
    )

    with pytest.raises(
        ValueError,
        match="^job_description cannot be empty\\.$",
    ):
        inference_service.rank_candidates_for_job(
            job_description="",
            candidates=[
                {
                    "candidate_id": "candidate-1",
                    "resume_text": "Jane Doe, Python developer",
                }
            ],
        )

    assert engine_calls == []


def test_rank_candidates_for_job_rejects_empty_candidates(monkeypatch):
    engine_calls = []

    def fake_get_inference_engine():
        engine_calls.append(True)
        raise AssertionError("Inference engine should not be requested.")

    monkeypatch.setattr(
        inference_service,
        "get_inference_engine",
        fake_get_inference_engine,
    )

    with pytest.raises(
        ValueError,
        match="^candidates cannot be empty\\.$",
    ):
        inference_service.rank_candidates_for_job(
            job_description="Backend Developer",
            candidates=[],
        )

    assert engine_calls == []

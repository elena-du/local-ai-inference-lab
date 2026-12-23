from local_ai_lab.adapters.ort_genai import OrtGenAIAdapter
from local_ai_lab.config import Workload
from local_ai_lab.metrics import TimingMetrics, summarize


def test_summary_preserves_outlier_visibility() -> None:
    result = summarize([1.0, 1.0, 1.0, 1.0, 100.0])
    assert result["median"] == 1.0
    assert result["maximum"] == 100.0
    assert result["p95"] is not None


def test_small_sample_omits_tail_percentiles() -> None:
    result = summarize([1.0, 2.0])
    assert result["p90"] is None
    assert result["p95"] is None


def test_timing_keeps_phases_separate() -> None:
    timing = TimingMetrics(model_load_seconds=1.0, cold_start_seconds=1.5, prefill_seconds=0.2, decode_seconds=0.3)
    assert timing.to_dict()["cold_start_seconds"] == 1.5
    assert timing.prefill_seconds != timing.decode_seconds


def test_ort_genai_ttft_includes_prompt_prefill() -> None:
    import time
    from types import SimpleNamespace

    class Generator:
        def __init__(self, *_):
            self.left = 2

        def append_tokens(self, _):
            time.sleep(0.05)

        def is_done(self):
            return self.left == 0

        def generate_next_token(self):
            self.left -= 1

        def get_next_tokens(self):
            return [7]

    adapter = OrtGenAIAdapter()
    adapter._og = SimpleNamespace(GeneratorParams=lambda _: SimpleNamespace(set_search_options=lambda **_: None), Generator=Generator)
    adapter._model, adapter._load_seconds = object(), 0.0
    adapter._tokenizer = SimpleNamespace(encode=lambda _: [1, 2, 3], decode=lambda _: "ok")
    timing = adapter.generate(Workload(id="w", name="w", task="generative", prompt="hi")).timing
    assert timing.prefill_seconds >= 0.05
    assert timing.ttft_seconds >= timing.prefill_seconds

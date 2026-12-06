import pandas as pd
import pytest

from rag.evaluate_rag import plot_ratings


def test_ratings_require_completed_pairs(tmp_path):
    data = pd.DataFrame({"question": ["q", "q"], "method": ["RAG", "LLM-only"],
                         "mode": ["mock", "mock"], "manual_correctness": [None, None],
                         "manual_faithfulness": [None, None]})
    path = tmp_path / "ratings.csv"
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Fill every"):
        plot_ratings(path, tmp_path)
    data["manual_correctness"] = [3, 2]
    data["manual_faithfulness"] = [4, 1]
    data.to_csv(path, index=False)
    assert plot_ratings(path, tmp_path).is_file()

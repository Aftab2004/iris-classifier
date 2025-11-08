from src.train import train_and_evaluate

def test_accuracy_at_least_0_9():
    result = train_and_evaluate(test_size=0.2, random_state=42)
    assert result.accuracy >= 0.9

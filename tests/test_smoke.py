import unittest

from complaint_router.data import generate_synthetic_complaints
from complaint_router.model import ComplaintRouterModel, train_test_split
from complaint_router.schemas import ComplaintRecord


class SmokeTest(unittest.TestCase):
    def test_train_evaluate_predict(self) -> None:
        complaints = generate_synthetic_complaints(n=120, seed=11)
        train_set, test_set = train_test_split(complaints, test_size=0.25, seed=11)
        model = ComplaintRouterModel().fit(train_set)
        metrics = model.evaluate(test_set)
        self.assertGreaterEqual(metrics["priority_accuracy"], 0.7)

        complaint = ComplaintRecord(
            complaint_id="CMP-TEST",
            submitted_at=complaints[0].submitted_at,
            text="Street light near school is not working and the area is unsafe at night",
            language="en",
            zone="central",
        )
        result = model.predict(complaint)
        self.assertEqual(len(result.recommended_officers), 3)
        self.assertEqual(len(result.similar_complaints), 3)


if __name__ == "__main__":
    unittest.main()

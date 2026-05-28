from __future__ import annotations

import pickle
import random
from pathlib import Path

import numpy as np

from complaint_router.features import FeaturePipeline
from complaint_router.metrics import (
    accuracy_score,
    macro_f1_score,
    mean_absolute_error,
    top_k_accuracy,
)
from complaint_router.officers import CATEGORY_TO_DEPARTMENT, default_officers
from complaint_router.schemas import (
    ComplaintRecord,
    Officer,
    OfficerRecommendation,
    PredictionResult,
    Priority,
    SimilarComplaint,
)


class MultinomialNaiveBayes:
    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = alpha
        self.classes_: list[str] = []
        self.class_log_prior_: np.ndarray | None = None
        self.feature_log_prob_: np.ndarray | None = None

    def fit(self, x_matrix: np.ndarray, labels: list[str]) -> "MultinomialNaiveBayes":
        self.classes_ = sorted(set(labels))
        class_count = np.array([labels.count(label) for label in self.classes_], dtype=float)
        self.class_log_prior_ = np.log(class_count / class_count.sum())

        feature_count = np.zeros((len(self.classes_), x_matrix.shape[1]), dtype=float)
        for class_index, label in enumerate(self.classes_):
            rows = [index for index, value in enumerate(labels) if value == label]
            feature_count[class_index] = x_matrix[rows].sum(axis=0)
        smoothed = feature_count + self.alpha
        self.feature_log_prob_ = np.log(smoothed / smoothed.sum(axis=1, keepdims=True))
        return self

    def _joint_log_likelihood(self, x_matrix: np.ndarray) -> np.ndarray:
        if self.class_log_prior_ is None or self.feature_log_prob_ is None:
            raise RuntimeError("classifier must be fitted before prediction")
        return x_matrix @ self.feature_log_prob_.T + self.class_log_prior_

    def predict(self, x_matrix: np.ndarray) -> list[str]:
        scores = self._joint_log_likelihood(x_matrix)
        return [self.classes_[index] for index in np.argmax(scores, axis=1)]

    def predict_proba(self, x_matrix: np.ndarray) -> np.ndarray:
        scores = self._joint_log_likelihood(x_matrix)
        scores -= scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        return exp_scores / exp_scores.sum(axis=1, keepdims=True)


class RidgeRegressor:
    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.weights_: np.ndarray | None = None

    def fit(self, x_matrix: np.ndarray, targets: list[float]) -> "RidgeRegressor":
        x_augmented = np.hstack([np.ones((x_matrix.shape[0], 1)), x_matrix])
        y_vector = np.array(targets, dtype=float)
        regularizer = np.eye(x_augmented.shape[1]) * self.alpha
        regularizer[0, 0] = 0.0
        gram = x_augmented.T @ x_augmented + regularizer
        right = x_augmented.T @ y_vector
        try:
            self.weights_ = np.linalg.solve(gram, right)
        except np.linalg.LinAlgError:
            self.weights_ = np.linalg.pinv(gram) @ right
        return self

    def predict(self, x_matrix: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("regressor must be fitted before prediction")
        x_augmented = np.hstack([np.ones((x_matrix.shape[0], 1)), x_matrix])
        return x_augmented @ self.weights_


class ComplaintRouterModel:
    def __init__(self, officers: list[Officer] | None = None) -> None:
        self.officers = officers or default_officers()
        self.features = FeaturePipeline(max_features=1200, min_df=2)
        self.priority_model = MultinomialNaiveBayes(alpha=0.35)
        self.category_model = MultinomialNaiveBayes(alpha=0.35)
        self.eta_model = RidgeRegressor(alpha=2.0)
        self.train_complaints: list[ComplaintRecord] = []
        self.train_text_vectors: np.ndarray | None = None
        self.officer_vectors: np.ndarray | None = None

    def fit(self, complaints: list[ComplaintRecord]) -> "ComplaintRouterModel":
        if not complaints:
            raise ValueError("at least one training complaint is required")
        self.train_complaints = complaints
        self.features.fit(complaints)
        full_x = self.features.transform(complaints)
        text_x = self.features.text_matrix(complaints)

        priority_labels = [self._require(complaint.priority, "priority").value for complaint in complaints]
        category_labels = [self._require(complaint.category, "category") for complaint in complaints]
        eta_targets = [float(self._require(complaint.eta_days, "eta_days")) for complaint in complaints]

        self.priority_model.fit(full_x, priority_labels)
        self.category_model.fit(full_x, category_labels)
        self.eta_model.fit(full_x, eta_targets)
        self.train_text_vectors = text_x
        self.officer_vectors = self.features.vectorizer.transform([officer.profile_text for officer in self.officers])
        return self

    def predict(self, complaint: ComplaintRecord, top_k: int = 3) -> PredictionResult:
        full_x = self.features.transform([complaint])
        category = self.category_model.predict(full_x)[0]
        priority = Priority(self.priority_model.predict(full_x)[0])
        eta_days = float(max(1.0, round(self.eta_model.predict(full_x)[0], 1)))
        officers = self.recommend_officers(complaint, category, top_k=top_k)
        similar = self.find_similar(complaint, k=top_k)
        return PredictionResult(
            complaint_id=complaint.complaint_id,
            predicted_category=category,
            predicted_priority=priority,
            predicted_eta_days=eta_days,
            recommended_officers=officers,
            similar_complaints=similar,
        )

    def recommend_officers(
        self,
        complaint: ComplaintRecord,
        predicted_category: str,
        top_k: int = 3,
    ) -> list[OfficerRecommendation]:
        if self.officer_vectors is None:
            raise RuntimeError("model must be fitted before officer recommendation")
        complaint_vector = self.features.vectorizer.transform([complaint.combined_text])[0]
        semantic_scores = self.officer_vectors @ complaint_vector
        expected_department = CATEGORY_TO_DEPARTMENT.get(predicted_category, predicted_category)
        scored: list[tuple[float, Officer, list[str]]] = []
        for index, officer in enumerate(self.officers):
            reasons: list[str] = []
            department_match = 1.0 if officer.department == expected_department else 0.0
            if department_match:
                reasons.append(f"department matches {expected_department}")
            language_match = 1.0 if complaint.language in officer.languages else 0.0
            if language_match:
                reasons.append(f"supports {complaint.language}")
            zone_match = 1.0 if complaint.zone in officer.zones else 0.0
            if zone_match:
                reasons.append(f"covers {complaint.zone} zone")
            capacity = max(0.0, 1.0 - officer.open_case_count / max(officer.max_workload, 1))
            score = (
                0.42 * float(semantic_scores[index])
                + 0.32 * department_match
                + 0.10 * language_match
                + 0.08 * zone_match
                + 0.08 * capacity
            )
            if not reasons:
                reasons.append("closest semantic profile")
            scored.append((score, officer, reasons))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            OfficerRecommendation(
                officer_id=officer.officer_id,
                name=officer.name,
                department=officer.department,
                score=round(float(score), 4),
                reasons=reasons,
            )
            for score, officer, reasons in scored[:top_k]
        ]

    def find_similar(self, complaint: ComplaintRecord, k: int = 3) -> list[SimilarComplaint]:
        if self.train_text_vectors is None:
            raise RuntimeError("model must be fitted before similarity search")
        query = self.features.vectorizer.transform([complaint.combined_text])[0]
        scores = self.train_text_vectors @ query
        ranked_indices = np.argsort(scores)[::-1][:k]
        results: list[SimilarComplaint] = []
        for index in ranked_indices:
            match = self.train_complaints[int(index)]
            results.append(
                SimilarComplaint(
                    complaint_id=match.complaint_id,
                    score=round(float(scores[index]), 4),
                    category=self._require(match.category, "category"),
                    priority=self._require(match.priority, "priority"),
                    text=match.text,
                )
            )
        return results

    def evaluate(self, complaints: list[ComplaintRecord]) -> dict[str, object]:
        full_x = self.features.transform(complaints)
        category_true = [self._require(item.category, "category") for item in complaints]
        priority_true = [self._require(item.priority, "priority").value for item in complaints]
        eta_true = [float(self._require(item.eta_days, "eta_days")) for item in complaints]

        category_pred = self.category_model.predict(full_x)
        priority_pred = self.priority_model.predict(full_x)
        eta_pred = [max(1.0, float(value)) for value in self.eta_model.predict(full_x)]
        routed = [
            [officer.officer_id for officer in self.recommend_officers(item, category, top_k=3)]
            for item, category in zip(complaints, category_pred)
        ]
        assigned = [self._require(item.assigned_officer_id, "assigned_officer_id") for item in complaints]
        return {
            "samples": len(complaints),
            "priority_accuracy": round(accuracy_score(priority_true, priority_pred), 4),
            "priority_macro_f1": round(macro_f1_score(priority_true, priority_pred), 4),
            "category_accuracy": round(accuracy_score(category_true, category_pred), 4),
            "category_macro_f1": round(macro_f1_score(category_true, category_pred), 4),
            "eta_mae_days": round(mean_absolute_error(eta_true, eta_pred), 4),
            "officer_top3_accuracy": round(top_k_accuracy(assigned, routed, k=3), 4),
        }

    @staticmethod
    def _require(value: object, field_name: str) -> object:
        if value is None:
            raise ValueError(f"training complaint missing {field_name}")
        return value


def train_test_split(
    complaints: list[ComplaintRecord],
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[list[ComplaintRecord], list[ComplaintRecord]]:
    rng = random.Random(seed)
    shuffled = list(complaints)
    rng.shuffle(shuffled)
    cut = int(len(shuffled) * (1.0 - test_size))
    return shuffled[:cut], shuffled[cut:]


def save_model(model: ComplaintRouterModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(model, file)


def load_model(path: Path) -> ComplaintRouterModel:
    with path.open("rb") as file:
        model = pickle.load(file)
    if not isinstance(model, ComplaintRouterModel):
        raise TypeError(f"{path} does not contain a ComplaintRouterModel")
    return model

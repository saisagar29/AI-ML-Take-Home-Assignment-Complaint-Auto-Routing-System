from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from complaint_router.data import generate_synthetic_complaints
from complaint_router.model import ComplaintRouterModel, load_model, save_model, train_test_split
from complaint_router.schemas import ComplaintRecord, MediaAttachment, MediaType


DEFAULT_MODEL_PATH = Path("artifacts/router_model.pkl")


def command_train(args: argparse.Namespace) -> None:
    complaints = generate_synthetic_complaints(n=args.samples, seed=args.seed)
    train_set, test_set = train_test_split(complaints, test_size=args.test_size, seed=args.seed)
    model = ComplaintRouterModel().fit(train_set)
    metrics = model.evaluate(test_set)
    save_model(model, args.model)
    print(json.dumps({"saved_model": str(args.model), "metrics": metrics}, indent=2))


def command_evaluate(args: argparse.Namespace) -> None:
    model = load_model(args.model)
    complaints = generate_synthetic_complaints(n=args.samples, seed=args.seed)
    _, test_set = train_test_split(complaints, test_size=args.test_size, seed=args.seed)
    print(json.dumps(model.evaluate(test_set), indent=2))


def command_predict(args: argparse.Namespace) -> None:
    model = load_model(args.model)
    attachments: list[MediaAttachment] = []
    if args.audio_transcript:
        attachments.append(
            MediaAttachment(
                media_type=MediaType.AUDIO,
                transcript=args.audio_transcript,
                duration_seconds=args.audio_duration,
                language=args.language,
            )
        )
    if args.video_transcript:
        attachments.append(
            MediaAttachment(
                media_type=MediaType.VIDEO,
                transcript=args.video_transcript,
                duration_seconds=args.video_duration,
                language=args.language,
            )
        )
    complaint = ComplaintRecord(
        complaint_id=args.complaint_id,
        submitted_at=datetime.now(),
        text=args.text,
        language=args.language,
        zone=args.zone,
        channel=args.channel,
        attachments=attachments,
    )
    result = model.predict(complaint, top_k=args.top_k)
    print(json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline AI/ML complaint auto-routing system")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="train local models on generated training data")
    train_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    train_parser.add_argument("--samples", type=int, default=720)
    train_parser.add_argument("--seed", type=int, default=7)
    train_parser.add_argument("--test-size", type=float, default=0.2)
    train_parser.set_defaults(func=command_train)

    evaluate_parser = subparsers.add_parser("evaluate", help="evaluate a saved model")
    evaluate_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    evaluate_parser.add_argument("--samples", type=int, default=720)
    evaluate_parser.add_argument("--seed", type=int, default=7)
    evaluate_parser.add_argument("--test-size", type=float, default=0.2)
    evaluate_parser.set_defaults(func=command_evaluate)

    predict_parser = subparsers.add_parser("predict", help="route one complaint")
    predict_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    predict_parser.add_argument("--complaint-id", default="CMP-NEW-001")
    predict_parser.add_argument("--text", required=True)
    predict_parser.add_argument("--language", default="en")
    predict_parser.add_argument("--zone", default="central")
    predict_parser.add_argument("--channel", choices=["web", "mobile", "phone", "kiosk"], default="web")
    predict_parser.add_argument("--audio-transcript", default="")
    predict_parser.add_argument("--audio-duration", type=float, default=None)
    predict_parser.add_argument("--video-transcript", default="")
    predict_parser.add_argument("--video-duration", type=float, default=None)
    predict_parser.add_argument("--top-k", type=int, default=3)
    predict_parser.set_defaults(func=command_predict)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

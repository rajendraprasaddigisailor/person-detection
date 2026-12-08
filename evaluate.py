"""Accuracy & Threshold Evaluation Tool for Person Security Monitor.

Evaluates registered and stranger test images against faces.pkl using the same
pluggable face recognition backend (SFace or InsightFace), top-3 average score,
and match margin logic as app.py.

Expected folder layout:
  test_images/
    registered/
      <person_name>/
        *.jpg / *.png
    strangers/
      *.jpg / *.png
"""

import argparse
import os
import sys

import cv2

import app as monitor_app

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def list_images(folder: str) -> list[str]:
    if not os.path.isdir(folder):
        return []
    files = []
    for entry in sorted(os.listdir(folder)):
        if entry.startswith("."):
            continue
        full = os.path.join(folder, entry)
        if os.path.isfile(full) and entry.lower().endswith(IMAGE_EXTENSIONS):
            files.append(full)
    return files


def extract_primary_embedding(backend, image_path: str):
    """Detect faces in an image and return (embedding, det_score, width) for the largest face."""
    img = cv2.imread(image_path)
    if img is None or img.size == 0:
        return None, "unreadable image"

    # Upscale small test images so YuNet / InsightFace detects smaller faces reliably
    h, w = img.shape[:2]
    scale = 1.0
    if min(h, w) < 320:
        scale = min(3.0, 320.0 / max(1, min(h, w)))
        det_img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_LINEAR)
    else:
        det_img = img

    faces = backend.detect_and_embed(det_img, min_score=0.50)
    if not faces:
        return None, "no face detected"

    # Pick the largest face (highest pixel area)
    best = max(faces, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
    return best["embedding"], "ok"


def evaluate_dataset(
    test_dir: str,
    faces_path: str,
    backend_name: str,
    current_threshold: float,
    margin: float,
) -> int:
    reg_root = os.path.join(test_dir, "registered")
    strangers_root = os.path.join(test_dir, "strangers")

    if not os.path.isdir(test_dir):
        print(f"[!] Test directory not found: {test_dir}")
        print("Create the following structure and add .jpg/.png face photos:")
        print(f"  {reg_root}/<name>/*.jpg")
        print(f"  {strangers_root}/*.jpg")
        return 1

    registered_db = monitor_app.load_faces_file(faces_path)
    if not registered_db:
        print(f"[!] No registered embeddings found in {faces_path}.")
        print("Register at least one person via the web UI first.")
        return 1

    backend = monitor_app.create_face_backend(backend_name)
    print("=" * 72)
    print(f"Face Recognition Evaluation ({backend_name.upper()})")
    print(f"Registered people in {os.path.basename(faces_path)}: {', '.join(sorted(registered_db.keys()))}")
    print(f"Current MATCH_THRESHOLD={current_threshold:.3f} | MATCH_MARGIN={margin:.3f}")
    print("=" * 72)

    reg_records: list[dict[str, object]] = []
    if os.path.isdir(reg_root):
        for person_name in sorted(os.listdir(reg_root)):
            person_dir = os.path.join(reg_root, person_name)
            if not os.path.isdir(person_dir):
                continue
            for img_path in list_images(person_dir):
                emb, status = extract_primary_embedding(backend, img_path)
                scores = monitor_app.score_embedding_per_person(emb, registered_db) if emb is not None else []
                reg_records.append(
                    {
                        "path": img_path,
                        "expected": person_name,
                        "status": status,
                        "scores": scores,
                    }
                )

    stranger_records: list[dict[str, object]] = []
    for img_path in list_images(strangers_root):
        emb, status = extract_primary_embedding(backend, img_path)
        scores = monitor_app.score_embedding_per_person(emb, registered_db) if emb is not None else []
        stranger_records.append(
            {
                "path": img_path,
                "expected": None,
                "status": status,
                "scores": scores,
            }
        )

    if not reg_records and not stranger_records:
        print(f"[!] No images found under {reg_root} or {strangers_root}.")
        return 1

    def eval_at_threshold(thresh: float) -> tuple[int, int, int, int]:
        correct = 0
        false_rejects = 0
        misidentified = 0
        false_accepts = 0

        for rec in reg_records:
            scores = rec["scores"]
            if not scores:
                false_rejects += 1
                continue
            pred_name, _, _ = monitor_app.decide_match_from_scores(scores, thresh, margin)
            if pred_name == rec["expected"]:
                correct += 1
            elif pred_name is None:
                false_rejects += 1
            else:
                misidentified += 1

        for rec in stranger_records:
            scores = rec["scores"]
            if not scores:
                continue
            pred_name, _, _ = monitor_app.decide_match_from_scores(scores, thresh, margin)
            if pred_name is not None:
                false_accepts += 1

        return correct, false_rejects, misidentified, false_accepts

    correct, fr, misid, fa = eval_at_threshold(current_threshold)
    total_reg = len(reg_records)
    total_strangers = len(stranger_records)

    print(f"\nResults at MATCH_THRESHOLD={current_threshold:.3f}:")
    print(f"  Registered samples:   {total_reg}")
    print(f"  Correct recognitions: {correct} / {total_reg}")
    print(f"  False rejects (shown as Unknown): {fr}")
    if misid:
        print(f"  Misidentified (wrong registered name): {misid}")
    print(f"  Stranger samples:     {total_strangers}")
    print(f"  False accepts (stranger matched): {fa}")

    # Detailed error listing
    mistakes = []
    for rec in reg_records:
        scores = rec["scores"]
        if not scores:
            mistakes.append(f"  [FR] {rec['path']} (expected={rec['expected']}, {rec['status']})")
            continue
        pred, bscore, sscore = monitor_app.decide_match_from_scores(scores, current_threshold, margin)
        if pred != rec["expected"]:
            top_info = f"top={scores[0][0]}:{scores[0][1]:.3f}" if scores else "no_scores"
            mistakes.append(
                f"  [{'FR' if pred is None else 'MISID'}] {rec['path']} (expected={rec['expected']}, predicted={pred}, {top_info}, second={sscore:.3f})"
            )

    for rec in stranger_records:
        scores = rec["scores"]
        if not scores:
            continue
        pred, bscore, sscore = monitor_app.decide_match_from_scores(scores, current_threshold, margin)
        if pred is not None:
            mistakes.append(
                f"  [FA] {rec['path']} (matched={pred}, score={bscore:.3f}, second={sscore:.3f})"
            )

    if mistakes:
        print("\nMismatches:")
        for line in mistakes[:30]:
            print(line)

    # Sweep thresholds to recommend optimal MATCH_THRESHOLD
    candidates = [round(0.20 + 0.01 * i, 2) for i in range(56)]
    best_t = current_threshold
    best_obj = -1e9
    best_stats = (correct, fr, misid, fa)
    for t in candidates:
        c, r, m, a = eval_at_threshold(t)
        reg_acc = (c / total_reg) if total_reg else 1.0
        str_acc = ((total_strangers - a) / total_strangers) if total_strangers else 1.0
        # Strongly penalize false accepts and misidentifications
        obj = (reg_acc + str_acc) - (2.0 * (a / max(1, total_strangers))) - (0.5 * (m / max(1, total_reg)))
        # Prefer thresholds closer to default on ties
        obj -= abs(t - current_threshold) * 0.001
        if obj > best_obj:
            best_obj = obj
            best_t = t
            best_stats = (c, r, m, a)

    bc, br, bm, ba = best_stats
    print("\n" + "-" * 72)
    print(f"Recommended MATCH_THRESHOLD: {best_t:.2f}")
    print(
        f"  At {best_t:.2f} -> Correct: {bc}/{total_reg}, False Rejects: {br}, Misidentified: {bm}, False Accepts: {ba}"
    )
    print("=" * 72)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate face recognition accuracy and recommend MATCH_THRESHOLD.")
    parser.add_argument("--test-dir", default=os.path.join(monitor_app.BASE_DIR, "test_images"))
    parser.add_argument("--faces", default=monitor_app.FACES_PKL_PATH)
    parser.add_argument("--backend", default=monitor_app.FACE_BACKEND, choices=["sface", "insightface"])
    parser.add_argument("--threshold", type=float, default=monitor_app.MATCH_THRESHOLD)
    parser.add_argument("--margin", type=float, default=monitor_app.MATCH_MARGIN)
    args = parser.parse_args()

    return evaluate_dataset(
        test_dir=args.test_dir,
        faces_path=args.faces,
        backend_name=args.backend,
        current_threshold=args.threshold,
        margin=args.margin,
    )


if __name__ == "__main__":
    raise SystemExit(main())

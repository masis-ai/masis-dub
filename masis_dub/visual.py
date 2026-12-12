"""Conservative, shot-local mouth activity. Never infer identity across cuts."""

import numpy as np


def mouth_activity(path, lines, model, offset=0):
    import cv2 as cv

    cap = cv.VideoCapture(path)
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        if not (cap.isOpened() and fps > 0 and lines):
            return
        cap.set(cv.CAP_PROP_POS_MSEC, offset * 1000)
        detector = cv.FaceDetectorYN.create(model, "", (480, 270), 0.87)
        step = max(1, round(fps / 8))
        previous, prior_frame = [], None
        counter = frame = idx = 0
        votes = [{} for _ in lines]
        while idx < len(lines) and cap.grab():
            frame += 1
            if (frame - 1) % step:
                continue
            t = (frame - 1) / fps
            while idx < len(lines) and lines[idx]["b"] <= t:
                idx += 1
            if idx == len(lines):
                break
            if t < lines[idx]["a"]:
                previous = []
                continue
            ok, image = cap.retrieve()
            if not ok:
                break
            height = min(640, max(64, round(480 * image.shape[0] / image.shape[1])))
            image = cv.resize(image, (480, height))
            detector.setInputSize((480, height))
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
            if prior_frame is not None and cv.absdiff(gray, prior_frame).mean() > 32:
                previous = []
            prior_frame = gray
            faces = detector.detect(image)[1]
            current = []
            for row in [] if faces is None else faces:
                x, y, w, h = row[:4]
                if w < 42 or h < 44 or min(x, y) < 0 or x + w >= 480 or y + h >= height:
                    continue
                # Align eyes and nose before comparing lip motion with cheek motion.
                matrix = cv.getAffineTransform(
                    row[4:10].reshape(3, 2), np.float32([[18, 22], [46, 22], [32, 36]])
                )
                patch = cv.warpAffine(gray, matrix, (64, 64))
                center = np.array([x + w / 2, y + h / 2])
                matches = [
                    p for p in previous if np.linalg.norm(p[0] - center) < w * 0.3 and 0.78 < p[1] / w < 1.28
                ]
                if len(matches) == 1:
                    old = matches[0]
                    previous = [p for p in previous if p is not old]
                    track = old[2]
                    diff = cv.absdiff(patch, old[3])
                    base = diff[24:40].mean()
                    motion = diff[41:58, 15:49].mean()
                    if base < 22 and motion > 1.6 * base + 4:
                        votes[idx][track] = votes[idx].get(track, 0) + 1
                else:
                    counter += 1
                    track = counter
                current.append((center, w, track, patch))
            previous = current
        for line, tally in zip(lines, votes):
            ranked = sorted(tally, key=tally.get, reverse=True)
            if (
                ranked
                and tally[ranked[0]] >= 3
                and (len(ranked) == 1 or tally[ranked[0]] >= 3 * tally[ranked[1]])
            ):
                line["mouth_track"] = ranked[0]
    finally:
        cap.release()

"""Compatibility of an SEM crop with each GDS class, higher scores mean closer matches.

The shifted template score implements the normalized squared-difference metric
used by ChipSuite Algorithm3_2 (github.com/emsec/ChipSuite). Here each class
gets one representative training crop, and the search runs on fixed-size crops.
This is a baseline inspired by the image stage of the published method.
"""

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import LinearSVC


def _unit_rows(values, *, center=False):
    rows = np.asarray(values, dtype=np.float32).reshape(len(values), -1)
    if center:
        rows = rows - rows.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.maximum(norms, 1e-8)


def _pool(images, width=16, height=12):
    return np.stack([
        cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA).ravel()
        for image in images
    ]).astype(np.float32)


def _hog(image):
    resized = cv2.resize(image, (48, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    gy, gx = np.gradient(resized)
    angles = (np.arctan2(gy, gx) % np.pi) * (9 / np.pi)
    lower = np.floor(angles).astype(np.int32)
    frac = angles - lower
    mag = np.hypot(gx, gy)
    row, col = np.ogrid[:32, :48]
    cell = row // 8 * 6 + col // 8
    counts = np.bincount((cell * 9 + lower % 9).ravel(),
                         (mag * (1 - frac)).ravel(), minlength=4 * 6 * 9)
    counts += np.bincount((cell * 9 + (lower + 1) % 9).ravel(),
                          (mag * frac).ravel(), minlength=4 * 6 * 9)
    hist = counts.reshape(4, 6, 9)
    blocks = np.lib.stride_tricks.sliding_window_view(hist, (2, 2), axis=(0, 1))
    blocks = _unit_rows(blocks.reshape(-1, 36))
    return _unit_rows(np.minimum(blocks, 0.2)).ravel()


def _features(images):
    gradients = np.stack([_hog(image) for image in images])
    brightness = _unit_rows(_pool(images), center=True)
    return gradients, brightness


def fit_image_templates(train, labels, n_classes):
    """Build both kinds of training-only templates in the same class order."""
    train_unit = _unit_rows(train, center=True)
    means = np.stack([train_unit[labels == k].mean(axis=0) for k in range(n_classes)])

    # Choose the real example with greatest correlation to its class mean.
    # Both template selection and means use training images exclusively.
    references = []
    for k in range(n_classes):
        indexes = np.flatnonzero(labels == k)
        representative = indexes[np.argmax(train_unit[indexes] @ means[k])]
        references.append(cv2.GaussianBlur(train[representative], (5, 5), 0))

    height, width = train.shape[1:]
    radius_y, radius_x = max(1, round(0.06 * height)), max(1, round(0.06 * width))
    padded = [
        cv2.copyMakeBorder(ref, radius_y, radius_y, radius_x, radius_x,
                           cv2.BORDER_CONSTANT, value=127)
        for ref in references
    ]
    return _unit_rows(means), padded


def _template_scores(train, labels, test, n_classes):
    means, padded = fit_image_templates(train, labels, n_classes)
    zncc = _unit_rows(test, center=True) @ means.T
    shifted = np.empty((len(test), n_classes), dtype=np.float32)
    for index, image in enumerate(test):
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        for k, ref in enumerate(padded):
            errors = cv2.matchTemplate(ref, blurred, cv2.TM_SQDIFF_NORMED)
            shifted[index, k] = 1 - errors.min()
    return zncc, shifted


def fit_predict_classical(X_train, y_train, X_val, y_val, X_test, seed=42):
    """Fit on X_train alone. Return one N-by-K score matrix per method.

    Images must be grayscale uint8 with a common geometry, one image per row.
    The unused validation arguments give the neural and classical methods
    identical calling conventions. The caller calibrates alarm thresholds.
    """
    train = np.ascontiguousarray(X_train)
    test = np.ascontiguousarray(X_test)
    labels = np.asarray(y_train)
    if train.ndim != 3 or test.ndim != 3 or train.shape[1:] != test.shape[1:]:
        raise ValueError("Training and query crops must have common H x W dimensions.")
    if train.dtype != np.uint8 or test.dtype != np.uint8:
        raise ValueError("Expected uint8 crops.")
    if len(train) != len(labels) or labels.ndim != 1 or len(test) == 0:
        raise ValueError("Expected training labels for every crop and nonempty queries.")
    classes = np.unique(labels)
    if len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("Training labels must cover consecutive class IDs from zero.")

    zncc, shifted = _template_scores(train, labels, test, len(classes))
    grad_train, bright_train = _features(train)
    grad_test, bright_test = _features(test)

    # Distance to each class gives a continuous score even if other types
    # occupy all the nearest neighbors in an ordinary global kNN vote.
    nearest = np.empty_like(zncc)
    for k in classes:
        examples = bright_train[labels == k]
        search = NearestNeighbors(n_neighbors=min(3, len(examples)), algorithm="brute")
        search.fit(examples)
        dists, _ = search.kneighbors(bright_test)
        nearest[:, k] = -dists.mean(axis=1)

    svc = LinearSVC(C=1.0, class_weight="balanced", dual="auto",
                    random_state=seed, max_iter=5000)
    svc.fit(grad_train, labels)
    margins = svc.decision_function(grad_test)
    if margins.ndim == 1:  # scikit-learn returns one signed margin for two classes.
        margins = np.column_stack((-margins, margins))

    forest = ExtraTreesClassifier(n_estimators=128, min_samples_leaf=2,
                                  class_weight="balanced", random_state=seed, n_jobs=2)
    forest.fit(np.column_stack((bright_train, grad_train)), labels)
    votes = forest.predict_proba(np.column_stack((bright_test, grad_test)))

    return {
        "template_sqdiff_shift": shifted,
        "template_zncc": zncc,
        "intensity_knn": nearest,
        "hog_svm": margins.astype(np.float32),
        "extra_trees": votes.astype(np.float32),
    }

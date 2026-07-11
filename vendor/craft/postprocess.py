"""CRAFT box extraction derived from clovaai/CRAFT-pytorch (MIT)."""

from __future__ import annotations

import math

import cv2
import numpy as np


def get_detection_boxes(textmap, linkmap, text_threshold, link_threshold, low_text):
    text_score = cv2.threshold(textmap.copy(), low_text, 1, 0)[1]
    link_score = cv2.threshold(linkmap.copy(), link_threshold, 1, 0)[1]
    combined = np.clip(text_score + link_score, 0, 1).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(combined, connectivity=4)
    boxes = []
    for label_index in range(1, count):
        size = stats[label_index, cv2.CC_STAT_AREA]
        if size < 10 or np.max(textmap[labels == label_index]) < text_threshold:
            continue
        segment = np.zeros(textmap.shape, dtype=np.uint8)
        segment[labels == label_index] = 255
        segment[np.logical_and(link_score == 1, text_score == 0)] = 0
        x = stats[label_index, cv2.CC_STAT_LEFT]
        y = stats[label_index, cv2.CC_STAT_TOP]
        width = stats[label_index, cv2.CC_STAT_WIDTH]
        height = stats[label_index, cv2.CC_STAT_HEIGHT]
        iterations = int(math.sqrt(size * min(width, height) / (width * height)) * 2)
        sx, ex = max(0, x - iterations), min(textmap.shape[1], x + width + iterations + 1)
        sy, ey = max(0, y - iterations), min(textmap.shape[0], y + height + iterations + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1 + iterations, 1 + iterations))
        segment[sy:ey, sx:ex] = cv2.dilate(segment[sy:ey, sx:ex], kernel)
        points = np.roll(np.asarray(np.where(segment != 0)), 1, axis=0).T.reshape(-1, 2)
        box = cv2.boxPoints(cv2.minAreaRect(points))
        edge_a = np.linalg.norm(box[0] - box[1])
        edge_b = np.linalg.norm(box[1] - box[2])
        if abs(1 - max(edge_a, edge_b) / (min(edge_a, edge_b) + 1e-5)) <= 0.1:
            left, right = min(points[:, 0]), max(points[:, 0])
            top, bottom = min(points[:, 1]), max(points[:, 1])
            box = np.asarray([[left, top], [right, top], [right, bottom], [left, bottom]], dtype=np.float32)
        start = box.sum(axis=1).argmin()
        boxes.append(np.roll(box, 4 - start, 0))
    return boxes


def adjust_result_coordinates(boxes, ratio_width, ratio_height, ratio_net: float = 2.0):
    if boxes:
        result = np.asarray(boxes)
        result *= (ratio_width * ratio_net, ratio_height * ratio_net)
        return result
    return boxes

"""Estimate motion of compact LiDAR returns using only measured ranges and ego pose."""
from collections import deque
from math import isfinite

import numpy as np


class LidarMotion:
    """Append local vx, vy and spatial standard deviation for each horizontal beam.

    Horizontal returns represent visible surfaces, not persistent object IDs. A
    track may disappear when occluded. Unknown or very short tracks emit zeros.
    """

    beams = 32
    size = beams * 3

    def __init__(self, history_size, min_samples, range_m, cluster_gap_m, max_span_m,
                 association_m, speed_scale_m_s, spread_scale_m):
        if not (type(history_size) is int and type(min_samples) is int and 2 <= min_samples <= history_size):
            raise ValueError("Motion estimation requires at least two scans.")
        scales = (range_m, cluster_gap_m, max_span_m, association_m, speed_scale_m_s, spread_scale_m)
        if any(not isfinite(x) or x <= 0 for x in scales):
            raise ValueError("LiDAR motion parameters must be positive and finite.")
        self.history_size = history_size
        self.min_samples = min_samples
        self.range_m = range_m
        self.cluster_gap_m = cluster_gap_m
        self.max_span_m = max_span_m
        self.association_m = association_m
        self.speed_scale = speed_scale_m_s
        self.spread_scale = spread_scale_m
        self.reset()

    def reset(self):
        self.tracks = []
        self.timestamp = None

    def _clusters(self, position, directions, distances, max_range):
        # Project into the world frame *before* comparing scans so drone motion cancels.
        ranges = np.asarray(distances[:self.beams])
        valid = (ranges > 0) & (ranges < min(max_range, self.range_m))
        if not valid.any():
            return []
        points = position[:2] + directions[:self.beams, :2] * ranges[:, None]
        # Split at jumps in depth, including the wrap from the last beam to the first.
        linked = valid & np.roll(valid, 1) & (np.abs(ranges - np.roll(ranges, 1)) <= self.cluster_gap_m)
        clusters = []
        for start in np.flatnonzero(valid & ~linked):
            indices = [start]
            following = (start + 1) % self.beams
            while linked[following]:
                indices.append(following)
                following = (following + 1) % self.beams
            cloud = points[indices]
            if np.linalg.norm(np.ptp(cloud, axis=0)) <= self.max_span_m:
                clusters.append((indices, cloud.mean(axis=0)))
        return clusters

    def update(self, timestamp, position, directions, distances, max_range):
        if self.timestamp is not None and timestamp <= self.timestamp:
            self.reset()
        self.timestamp = timestamp
        clusters = self._clusters(position, directions, distances, max_range)
        # Associate close returns one-to-one. Do not bridge a missing detection.
        candidates = sorted(
            (np.linalg.norm(centre - track[-1][1]), i, j)
            for i, (_, centre) in enumerate(clusters) for j, track in enumerate(self.tracks)
        )
        matches = {}
        for distance, i, j in candidates:
            if distance > self.association_m:
                break
            if i not in matches and j not in matches.values():
                matches[i] = j

        features = np.zeros((self.beams, 3), dtype=np.float32)
        new_tracks = []
        for i, (indices, centre) in enumerate(clusters):
            track = self.tracks[matches[i]] if i in matches else deque(maxlen=self.history_size)
            track.append((timestamp, centre))
            new_tracks.append(track)
            if len(track) < self.min_samples:
                continue
            times = np.array([t for t, _ in track])
            points = np.array([point for _, point in track])
            times -= times.mean()
            points -= points.mean(axis=0)
            # Linear regression across the window is less sensitive than a two-scan delta.
            velocity = (times @ points) / (times @ times)
            spread = np.sqrt(np.mean(np.sum(points ** 2, axis=1)))
            # Beams 0 and 8 are the current forward and lateral axes.
            features[indices, :2] = directions[[0, self.beams // 4], :2] @ velocity / self.speed_scale
            features[indices, 2] = spread / self.spread_scale
        self.tracks = new_tracks
        return np.clip(features.ravel(), -1, 1)

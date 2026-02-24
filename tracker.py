"""
Robust People Tracker for unique person counting.

Uses IoU (Intersection-over-Union) + centroid distance with the
Hungarian algorithm for optimal frame-to-frame matching.
Includes a confirmation period so flickering detections don't
inflate the count.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from collections import OrderedDict


def _iou(boxA, boxB):
    """Compute Intersection-over-Union between two (x1,y1,x2,y2) boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / float(areaA + areaB - inter)


class TrackedPerson:
    """State for a single tracked person."""

    def __init__(self, person_id, centroid, bbox):
        self.id = person_id
        self.centroid = np.array(centroid, dtype=float)
        self.bbox = bbox  # (x1, y1, x2, y2)
        self.disappeared = 0  # consecutive frames missed
        self.hits = 1  # consecutive frames matched
        self.confirmed = False  # counted toward total?
        self.eye_contact_hits = 0  # frames with frontal face detected
        self.has_eye_contact = False  # current frame eye contact status

    def update(self, centroid, bbox, alpha=0.4):
        """Smooth-update position with exponential moving average."""
        self.centroid = (
            alpha * np.array(centroid, dtype=float) + (1 - alpha) * self.centroid
        )
        self.bbox = bbox
        self.disappeared = 0
        self.hits += 1


class CentroidTracker:
    """
    Tracks people across frames using IoU + centroid distance matching
    via the Hungarian algorithm.  Only counts a person after they have
    been consistently tracked for `min_hits` consecutive frames.
    """

    def __init__(
        self,
        max_disappeared=60,
        max_distance=150,
        min_iou=0.15,
        min_hits=8,
        min_eye_contact_hits=5,
    ):
        """
        Args:
            max_disappeared:     Frames a track survives without a detection.
            max_distance:        Max centroid px distance for a valid match.
            min_iou:             IoU threshold — matches below this use centroid
                                 distance as fallback.
            min_hits:            Consecutive detections required before a track
                                 is "confirmed" and counted.
            min_eye_contact_hits: Frames with eye contact required to confirm.
        """
        self.next_object_id = 0
        self.tracks: dict[int, TrackedPerson] = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.min_iou = min_iou
        self.min_hits = min_hits
        self.min_eye_contact_hits = min_eye_contact_hits
        self.total_count = 0

    # -- public interface ------------------------------------------------

    @property
    def objects(self):
        """Return {id: centroid} for confirmed tracks (backward compat)."""
        return OrderedDict(
            (t.id, t.centroid.astype(int)) for t in self.tracks.values() if t.confirmed
        )

    @property
    def all_tracks(self):
        """Return {id: TrackedPerson} including unconfirmed."""
        return self.tracks

    def update_eye_contact(self, face_boxes):
        """
        Check which tracked people have a frontal face detected.

        Args:
            face_boxes: list of (x1, y1, x2, y2) detected face bounding boxes.
        """
        for track in self.tracks.values():
            track.has_eye_contact = False
            tx1, ty1, tx2, ty2 = track.bbox
            tcx = (tx1 + tx2) / 2
            tcy = (ty1 + ty2) / 2

            for fx1, fy1, fx2, fy2 in face_boxes:
                fcx = (fx1 + fx2) / 2
                fcy = (fy1 + fy2) / 2
                # Face centroid must fall inside the person bounding box
                if tx1 <= fcx <= tx2 and ty1 <= fcy <= ty2:
                    track.has_eye_contact = True
                    track.eye_contact_hits += 1
                    break

            # Confirm: enough total hits AND enough eye contact frames
            if (
                not track.confirmed
                and track.hits >= self.min_hits
                and track.eye_contact_hits >= self.min_eye_contact_hits
            ):
                track.confirmed = True
                self.total_count += 1

    def update(self, rects):
        """
        Feed new detections and return confirmed tracks.

        Args:
            rects: list of (x1, y1, x2, y2) bounding boxes.

        Returns:
            OrderedDict  {id: centroid} for confirmed people.
        """
        # -- no detections this frame ------------------------------------
        if len(rects) == 0:
            for track in list(self.tracks.values()):
                track.disappeared += 1
                track.hits = 0
                if track.disappeared > self.max_disappeared:
                    del self.tracks[track.id]
            return self.objects

        # -- compute input centroids -------------------------------------
        input_centroids = []
        for x1, y1, x2, y2 in rects:
            input_centroids.append((int((x1 + x2) / 2), int((y1 + y2) / 2)))

        # -- no existing tracks → register all ---------------------------
        if len(self.tracks) == 0:
            for centroid, bbox in zip(input_centroids, rects):
                self._register(centroid, bbox)
            return self.objects

        # -- build cost matrix (Hungarian assignment) --------------------
        track_list = list(self.tracks.values())
        n_tracks = len(track_list)
        n_dets = len(rects)

        cost = np.full((n_tracks, n_dets), 1e5, dtype=float)

        for i, track in enumerate(track_list):
            for j, (det_centroid, det_bbox) in enumerate(zip(input_centroids, rects)):
                iou_val = _iou(track.bbox, det_bbox)
                cdist = np.linalg.norm(
                    track.centroid - np.array(det_centroid, dtype=float)
                )

                # Primary: IoU-based cost (lower is better)
                if iou_val >= self.min_iou:
                    cost[i, j] = 1.0 - iou_val
                # Fallback: centroid distance (normalised)
                elif cdist < self.max_distance:
                    cost[i, j] = cdist / self.max_distance
                # else: leave at 1e5 → infeasible

        row_indices, col_indices = linear_sum_assignment(cost)

        matched_rows = set()
        matched_cols = set()

        for row, col in zip(row_indices, col_indices):
            if cost[row, col] > 0.95:
                continue  # reject bad matches
            track_list[row].update(input_centroids[col], rects[col])
            # Confirmation is now handled by update_eye_contact()
            matched_rows.add(row)
            matched_cols.add(col)

        # -- handle unmatched tracks -------------------------------------
        for i in range(n_tracks):
            if i not in matched_rows:
                track_list[i].disappeared += 1
                track_list[i].hits = 0
                if track_list[i].disappeared > self.max_disappeared:
                    del self.tracks[track_list[i].id]

        # -- handle unmatched detections → new tracks --------------------
        for j in range(n_dets):
            if j not in matched_cols:
                self._register(input_centroids[j], rects[j])

        return self.objects

    # -- internals -------------------------------------------------------

    def _register(self, centroid, bbox):
        track = TrackedPerson(self.next_object_id, centroid, bbox)
        self.tracks[self.next_object_id] = track
        self.next_object_id += 1

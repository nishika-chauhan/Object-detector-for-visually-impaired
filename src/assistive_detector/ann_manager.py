"""Stateful announcement manager that prevents repetitive TTS chatter."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

from assistive_detector.distance import DistanceEstimator
from assistive_detector.models import Announcement, SpatialObject, Zone


@dataclass
class _HistoryEntry:
    last_spoken_at: float
    last_distance_m: float | None


def _humanize_class(class_name: str) -> str:
    return class_name.replace("_", " ").strip()


def format_announcement_text(
    class_name: str,
    zone: Zone,
    distance_m: float | None = None,
    include_distance: bool = True,
) -> str:
    """Format a concise spoken phrase for an object, zone, and optional distance."""
    label = _humanize_class(class_name)
    phrase_zone = "ahead" if zone == "ahead" else f"on the {zone}"
    if include_distance and distance_m is not None:
        if distance_m < 1.5:
            dist_text = "about 1 meter"
        else:
            dist_text = f"about {round(distance_m)} meters"
        return f"{label} {phrase_zone}, {dist_text}"
    return f"{label} {phrase_zone}"


class AnnouncementManager:
    """Deduplicates detections across frames using persistence, cooldowns, and priority.

    Key anti-repetition rules:
    1. Persistence filter: ignore one-frame glitches until seen in `min_persistence_frames`.
    2. Per-(class, zone) cooldown: suppress repeat announcements within `cooldown_seconds`
       (shorter `hazard_cooldown_seconds` for high-priority hazards).
    3. Approach trigger: allow an early re-announcement when estimated distance shrinks
       by at least `approach_ratio_threshold` (e.g., 35% closer).
    4. Global pacing & frame cap: enforce `global_min_gap_seconds` for non-critical items
       and speak at most `max_per_frame` items per update cycle.
    """

    def __init__(
        self,
        enabled: bool = True,
        cooldown_seconds: float = 5.0,
        hazard_cooldown_seconds: float = 3.0,
        global_min_gap_seconds: float = 1.8,
        approach_ratio_threshold: float = 0.35,
        max_announce_distance_m: float = 10.0,
        max_per_frame: int = 2,
        min_persistence_frames: int = 2,
        class_priority: Mapping[str, int] | None = None,
        default_priority: int = 3,
        hazard_priority_threshold: int = 8,
        distance_estimator: DistanceEstimator | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.cooldown_seconds = float(cooldown_seconds)
        self.hazard_cooldown_seconds = float(hazard_cooldown_seconds)
        self.global_min_gap_seconds = float(global_min_gap_seconds)
        self.approach_ratio_threshold = float(approach_ratio_threshold)
        self.max_announce_distance_m = float(max_announce_distance_m)
        self.max_per_frame = max(1, int(max_per_frame))
        self.min_persistence_frames = max(1, int(min_persistence_frames))
        self.class_priority = {
            str(k).strip().lower(): int(v) for k, v in (class_priority or {}).items()
        }
        self.default_priority = int(default_priority)
        self.hazard_priority_threshold = int(hazard_priority_threshold)
        self.distance_estimator = distance_estimator
        self._clock = clock or time.monotonic

        self._history: dict[tuple[str, Zone], _HistoryEntry] = {}
        self._persistence: dict[tuple[str, Zone], int] = {}
        self._last_any_spoken_at: float = float("-inf")

        # Stats useful for reporting repetition reduction in experiments
        self.total_candidates = 0
        self.total_announced = 0
        self.total_suppressed = 0

    @classmethod
    def from_config(
        cls,
        ann_cfg: Mapping,
        distance_estimator: DistanceEstimator | None = None,
        clock: Callable[[], float] | None = None,
    ) -> "AnnouncementManager":
        return cls(
            enabled=bool(ann_cfg.get("enabled", True)),
            cooldown_seconds=float(ann_cfg.get("cooldown_seconds", 5.0)),
            hazard_cooldown_seconds=float(ann_cfg.get("hazard_cooldown_seconds", 3.0)),
            global_min_gap_seconds=float(ann_cfg.get("global_min_gap_seconds", 1.8)),
            approach_ratio_threshold=float(ann_cfg.get("approach_ratio_threshold", 0.35)),
            max_announce_distance_m=float(ann_cfg.get("max_announce_distance_m", 10.0)),
            max_per_frame=int(ann_cfg.get("max_per_frame", 2)),
            min_persistence_frames=int(ann_cfg.get("min_persistence_frames", 2)),
            class_priority=ann_cfg.get("class_priority", {}),
            default_priority=int(ann_cfg.get("default_priority", 3)),
            distance_estimator=distance_estimator,
            clock=clock,
        )

    def reset(self) -> None:
        self._history.clear()
        self._persistence.clear()
        self._last_any_spoken_at = float("-inf")
        self.total_candidates = 0
        self.total_announced = 0
        self.total_suppressed = 0

    def priority_for(self, class_name: str) -> int:
        return self.class_priority.get(class_name.strip().lower(), self.default_priority)

    def _is_approaching(self, prev_dist: float | None, curr_dist: float | None) -> bool:
        if prev_dist is None or curr_dist is None or prev_dist <= 0:
            return False
        drop_ratio = (prev_dist - curr_dist) / prev_dist
        return drop_ratio >= self.approach_ratio_threshold

    def update(self, objects: Iterable[SpatialObject]) -> list[Announcement]:
        """Process one frame's detections and return announcements to speak now."""
        if not self.enabled:
            return []

        now = self._clock()

        # Group by (class, zone) keeping the closest (or highest-confidence) instance
        best_by_key: dict[tuple[str, Zone], SpatialObject] = {}
        for obj in objects:
            if (
                obj.distance_m is not None
                and obj.distance_m > self.max_announce_distance_m
            ):
                continue
            key = (obj.class_name.strip().lower(), obj.zone)
            prev = best_by_key.get(key)
            if prev is None:
                best_by_key[key] = obj
                continue
            if obj.distance_m is not None and prev.distance_m is not None:
                if obj.distance_m < prev.distance_m:
                    best_by_key[key] = obj
            elif obj.confidence > prev.confidence:
                best_by_key[key] = obj

        # Update consecutive-frame persistence counts
        seen_keys = set(best_by_key.keys())
        for key in list(self._persistence.keys()):
            if key not in seen_keys:
                del self._persistence[key]
        for key in seen_keys:
            self._persistence[key] = self._persistence.get(key, 0) + 1

        # Rank candidates: hazards & ahead first, then closest distance, then confidence
        def sort_key(item: tuple[tuple[str, Zone], SpatialObject]) -> tuple:
            (cls_name, zone), obj = item
            prio = self.priority_for(cls_name)
            zone_bonus = 1 if zone == "ahead" else 0
            dist_sort = obj.distance_m if obj.distance_m is not None else 999.0
            return (-prio, -zone_bonus, dist_sort, -obj.confidence)

        ranked = sorted(best_by_key.items(), key=sort_key)
        emitted: list[Announcement] = []

        for key, obj in ranked:
            self.total_candidates += 1
            cls_name, zone = key
            if self._persistence[key] < self.min_persistence_frames:
                self.total_suppressed += 1
                continue

            priority = self.priority_for(cls_name)
            is_hazard = priority >= self.hazard_priority_threshold
            cooldown = self.hazard_cooldown_seconds if is_hazard else self.cooldown_seconds

            entry = self._history.get(key)
            approaching = False
            if entry is not None:
                elapsed = now - entry.last_spoken_at
                approaching = self._is_approaching(entry.last_distance_m, obj.distance_m)
                if elapsed < cooldown and not approaching:
                    self.total_suppressed += 1
                    continue

            # Enforce global spacing for non-critical objects
            if not is_hazard and (now - self._last_any_spoken_at) < self.global_min_gap_seconds:
                self.total_suppressed += 1
                continue

            if len(emitted) >= self.max_per_frame:
                self.total_suppressed += 1
                continue

            include_dist = (
                self.distance_estimator.should_speak_distance(cls_name, obj.distance_m)
                if self.distance_estimator is not None
                else obj.distance_m is not None
            )
            text = format_announcement_text(
                class_name=cls_name,
                zone=zone,
                distance_m=obj.distance_m,
                include_distance=include_dist,
            )
            ann = Announcement(
                text=text,
                class_name=cls_name,
                zone=zone,
                priority=priority,
                distance_m=obj.distance_m,
                timestamp=now,
                interrupt=is_hazard and (zone == "ahead" or approaching),
            )
            emitted.append(ann)
            self._history[key] = _HistoryEntry(last_spoken_at=now, last_distance_m=obj.distance_m)
            self._last_any_spoken_at = now
            self.total_announced += 1

        return emitted

    @property
    def suppression_rate(self) -> float:
        """Fraction of candidate (class, zone) observations suppressed as duplicates."""
        if self.total_candidates == 0:
            return 0.0
        return self.total_suppressed / float(self.total_candidates)

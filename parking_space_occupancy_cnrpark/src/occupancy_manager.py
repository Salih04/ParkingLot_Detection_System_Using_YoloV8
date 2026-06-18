from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Literal, Optional

from src.classifier import ClassificationResult
from src.parking_space import ParkingSpace, ParkingStatus

logger = logging.getLogger(__name__)

UnknownPolicy = Literal["keep_previous", "treat_empty", "treat_unknown"]


@dataclass
class StatusChange:
    space_id: str
    previous_status: ParkingStatus
    new_status: ParkingStatus
    confidence: float
    timestamp: float


class OccupancyManager:
    def __init__(
        self,
        stable_frames: int = 5,
        unknown_policy: UnknownPolicy = "keep_previous",
    ) -> None:
        self.stable_frames = stable_frames
        self.unknown_policy = unknown_policy

    def _resolve_unknown(self, space: ParkingSpace) -> ParkingStatus:
        """Resolve UNKNOWN result according to policy."""
        if self.unknown_policy == "treat_empty":
            return ParkingStatus.EMPTY
        if self.unknown_policy == "treat_unknown":
            return ParkingStatus.UNKNOWN
        # keep_previous: preserve current confirmed status
        return space.current_status if space.current_status != ParkingStatus.UNKNOWN else ParkingStatus.UNKNOWN

    def update(
        self,
        space: ParkingSpace,
        result: Optional[ClassificationResult],
    ) -> Optional[StatusChange]:
        if result is None or result.status == ParkingStatus.UNKNOWN:
            candidate = self._resolve_unknown(space)
        else:
            candidate = result.status

        # Unknown policy = keep_previous means don't accumulate unknown frames
        if candidate == ParkingStatus.UNKNOWN and self.unknown_policy == "keep_previous":
            # Reset candidate counting, preserve confirmed status
            space.candidate_status = None
            space.candidate_count = 0
            return None

        if candidate != space.candidate_status:
            # New candidate; reset counter
            space.candidate_status = candidate
            space.candidate_count = 1
        else:
            space.candidate_count += 1

        if space.candidate_count >= self.stable_frames:
            # Confirm transition if status actually changed
            if candidate != space.current_status:
                previous = space.current_status
                now = time.time()
                change = StatusChange(
                    space_id=space.id,
                    previous_status=previous,
                    new_status=candidate,
                    confidence=result.confidence if result else 0.0,
                    timestamp=now,
                )
                space.current_status = candidate
                space.last_status_change_time = now
                space.current_status_started_at = now
                space.candidate_count = 0
                logger.info(
                    "Space %s: %s → %s (conf=%.2f)",
                    space.id, previous.value, candidate.value,
                    change.confidence,
                )
                return change

        return None

    def get_display_status(self, space: ParkingSpace) -> ParkingStatus:
        if (
            space.candidate_status is not None
            and space.candidate_status != space.current_status
            and 0 < space.candidate_count < self.stable_frames
        ):
            return ParkingStatus.UNKNOWN  # Yellow = pending
        return space.current_status

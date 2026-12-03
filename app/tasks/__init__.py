from __future__ import annotations

from app.tasks.base import BaseTask
from app.tasks.fire_alert import FireAlertTask
from app.tasks.general import GeneralSurveillanceTask
from app.tasks.illegal_parking import IllegalParkingTask
from app.tasks.people_count import PeopleCountingTask
from app.tasks.people_detect import PeopleDetectionTask


class TaskRegistry:
    """Registry holding pre-instantiated tasks for instant 0ms switching."""

    def __init__(self) -> None:
        ordered: list[BaseTask] = [
            PeopleDetectionTask(),
            PeopleCountingTask(),
            IllegalParkingTask(),
            FireAlertTask(),
            GeneralSurveillanceTask(),
        ]
        self._tasks: dict[str, BaseTask] = {task.task_id: task for task in ordered}

    def get(self, task_id: str) -> BaseTask:
        if task_id in self._tasks:
            return self._tasks[task_id]
        return self._tasks["people_detect"]

    def exists(self, task_id: str) -> bool:
        return task_id in self._tasks

    def list_metadata(self) -> list[dict[str, str]]:
        return [
            {
                "id": t.task_id,
                "name": t.name,
                "description": t.description,
                "uses_zone": t.uses_zone,
            }
            for t in self._tasks.values()
        ]

    def reset_all_trackers(self) -> None:
        for task in self._tasks.values():
            task.reset_tracker()

    def reset_counters(self, task_id: str | None = None) -> None:
        if task_id and task_id in self._tasks:
            self._tasks[task_id].reset_counters()
            return
        for task in self._tasks.values():
            task.reset_counters()

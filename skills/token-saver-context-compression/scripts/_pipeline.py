#!/usr/bin/env python3
"""Sequences of named processing steps."""

from __future__ import annotations

from dataclasses import dataclass
from inspect import isawaitable
from typing import Any, Callable

PipelineState = dict[str, Any]
PipelineFn = Callable[[PipelineState], PipelineState | Any]


class PipelineExecutionError(RuntimeError):
    """A step of the pipeline failed."""

    def __init__(self, *, stage_name: str, cause: Exception):
        self.stage_name = stage_name
        self.cause = cause
        super().__init__(f"The pipeline step '{stage_name}' failed: {cause}")


@dataclass(frozen=True)
class PipelineStage:
    """A named step."""

    name: str
    fn: PipelineFn


def run_pipeline(state: PipelineState, stages: list[PipelineStage]) -> PipelineState:
    """Run the steps in order. Each step must be a synchronous function."""
    current = state
    for stage in stages:
        try:
            result = stage.fn(current)
            if isawaitable(result):
                raise TypeError("The step is asynchronous. Use run_pipeline_async")
            current = result
        except Exception as exc:
            raise PipelineExecutionError(stage_name=stage.name, cause=exc) from exc
    return current


async def run_pipeline_async(state: PipelineState, stages: list[PipelineStage]) -> PipelineState:
    """Run the steps in order. A step can be a synchronous or asynchronous function."""
    current = state
    for stage in stages:
        try:
            result = stage.fn(current)
            if isawaitable(result):
                current = await result
            else:
                current = result
        except Exception as exc:
            raise PipelineExecutionError(stage_name=stage.name, cause=exc) from exc
    return current

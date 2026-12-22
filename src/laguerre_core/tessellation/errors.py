from __future__ import annotations


class SegmentationError(Exception):
    pass


class VoroExecutionError(SegmentationError):
    pass


class ConfigurationError(SegmentationError):
    pass

# Multi-object tracking

def init_tracker(tracker_name: str, **kwargs):
    """
    Initialize and return a tracker instance based on the tracker name.
    Supported: 'sort', 'bytetrack', 'deep_sort' (add more as needed).
    """
    tracker_name = tracker_name.lower()
    if tracker_name == "sort":
        try:
            from .sort.sort import Sort
            return Sort(**kwargs)
        except ImportError:
            raise ImportError("SORT tracker not found. Please install or add to PYTHONPATH.")
    elif tracker_name == "bytetrack":
        try:
            from .bytetrack.byte_tracker import BYTETracker
            return BYTETracker(**kwargs)
        except ImportError:
            raise ImportError("ByteTrack tracker not found. Please install or add to PYTHONPATH.")
    else:
        raise ValueError(f"Unknown tracker: {tracker_name}")

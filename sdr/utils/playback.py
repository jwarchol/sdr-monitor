CB_SCAN_MIN = 26_950_000
CB_SCAN_MAX = 27_430_000


def default_playback_mode(recording):
    if CB_SCAN_MIN <= recording.middle_frequency() <= CB_SCAN_MAX:
        return "AM"
    return recording.group.modulation

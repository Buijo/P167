"""
Labels of the EHUNAM subset used for training and testing (MC1-05 + MC1-06, single person).

Shared by the model and the test harness (anon_sanitizer.py, privacy_har.py) and by
dataset_organizer/prepare_har_data.py, which builds data/cache/ehunam_har.npz.
"""

# The activity order defines the integer labels and confusion-matrix axes.
ACTIVITIES = ["W", "J", "S", "F", "G", "T"]
ACTIVITY_NAMES = {
    "W": "walk", "J": "jump", "S": "stand",
    "F": "lie down", "G": "sit/stand up", "T": "seated",
}
# The person order defines identity labels. HEIGHTS maps the original IDs to metres.
PEOPLE = ["a", "b", "c", "d", "e", "f", "g"]
HEIGHTS = {"a": 1.73, "b": 1.71, "c": 1.58, "d": 1.80, "e": 1.88, "f": 1.68, "g": 1.66}  # m, EHUNAM paper

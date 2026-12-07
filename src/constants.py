"""Project-wide constants for the MCQ task."""

LABELS = ["A", "B", "C", "D", "E"]
NUM_OPTIONS = len(LABELS)
LABEL2IDX = {label: i for i, label in enumerate(LABELS)}

ID_COL = "id"
PROMPT_COL = "prompt"
ANSWER_COL = "answer"
LABEL_COL = "label"

TOP_K = 3

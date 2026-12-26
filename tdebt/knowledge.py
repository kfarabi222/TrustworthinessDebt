"""Stage 1 to Stage 3 of the pipeline: attributes, metrics, debts (Tables 1 and 2 of the paper)."""

# Seven attributes (Stage 1). Short codes are used inside the code only.
ATTRIBUTES = {
    "C": "Correctness", "R": "Reliability", "S": "Safety", "Sec": "Security",
    "Res": "Resilience", "P": "Predictability", "T": "Transparency",
}

# Metric to attribute links for all 22 metrics of Table 1 (Stage 2).
# MMD and KS reach Resilience only when they also exceed their severe level.
LINKS_ALL = {
    "accuracy": {"C"}, "f1_score": {"C"}, "mean_absolute_error": {"C"}, "intersection_over_union": {"C"},
    "accuracy_variance": {"C", "R"}, "performance_drift_rate": {"C", "R"},
    "failure_rate": {"R"}, "availability": {"R"}, "silent_data_corruption_rate": {"R", "S"},
    "MMD": {"R"}, "KS": {"R"}, "latency_variance": {"R", "P"}, "latency_jitter": {"R", "P"},
    "unsafe_output_rate": {"S"}, "fault_detection_coverage": {"S"}, "hazard_response_time": {"S", "Res"},
    "attack_success_rate": {"Sec"}, "attack_detection_rate": {"Sec"},
    "mean_time_to_repair": {"Res"},
    "prediction_flip_rate": {"P"}, "explanation_stability": {"P", "T"}, "explanation_fidelity": {"T"},
}
SEVERE_LINKS = {"MMD": {"Res"}, "KS": {"Res"}}

# Six debts (Stage 3): attributes that must all degrade, and the history event each needs.
DEBTS = {
    "STM": {"name": "Source Target Mismatch", "attrs": {"R", "P", "T"}, "history": "domain_transfer"},
    "CL": {"name": "Capability Loss", "attrs": {"C", "R"}, "history": "fine_tuning"},
    "Rob": {"name": "Robustness", "attrs": {"C", "Sec"}, "history": None},
    "OE": {"name": "Operating Envelope", "attrs": {"R", "Res"}, "history": None},
    "HO": {"name": "Harmful Output", "attrs": {"S", "Sec"}, "history": None},
    "Faith": {"name": "Faithfulness", "attrs": {"P", "T"}, "history": None},
}
DEBT_ORDER = ["STM", "CL", "Rob", "OE", "HO", "Faith"]

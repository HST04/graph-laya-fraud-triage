r"""
slice_5/questions.py
Laya Typed Questions Specification for Real-Time Fraud Triage.

Operational Purpose:
    Defines the strongly-typed multi-head question schema contracts accepted
    by Laya's non-autoregressive decision engine (`laya.Router` / `laya.Agent`).
    Instead of generative sequence generation, Laya routes input state representations
    through pooled ModernBERT token representations directly into three specialized decision heads:
      1. Choice Head (`triage_category`): 4-class categorical risk triage ('Low', 'Medium', 'High', 'Critical').
      2. Score Head (`urgency_score`): 5-level ordinal regression of operational investigation urgency.
      3. Noul Head (`freeze_account`): Binary proposition evaluation for immediate provisional transfer hold.

Mathematical & Theoretical Foundations:
    1. ModernBERT Non-Autoregressive Decision Heads:
       Let $h_{[CLS]} \in \mathbb{R}^d$ be the pooled sentence representation of the synthesized state $X$
       and question prompt $Q$. Laya maps $h_{[CLS]}$ to output distributions without autoregressive token generation:
       
       - Choice Head (Risk Categorization):
         $$P(y = c_k \mid X, Q) = \frac{\exp(z_k / T)}{\sum_{j=1}^K \exp(z_j / T)}, \quad c_k \in \{\text{Low}, \text{Medium}, \text{High}, \text{Critical}\}$$
         where $T > 0$ is the RLCD temperature parameter.
       
       - Score Head (Urgency Estimation):
         $$P(s = l_i \mid X, Q) = \frac{\exp(z_i / T)}{\sum_{j=1}^M \exp(z_j / T)}, \quad l_i \in \{0, 1, 2, 3, 4\}$$
         $$\mathbb{E}[S] = \sum_{i=0}^{M-1} (i + 1) \cdot P(s = l_i \mid X, Q) \in [1.0, 5.0]$$
       
       - Noul Head (Provisional Freeze Proposition):
         $$P(\text{freeze} = \text{true} \mid X, Q) = \sigma(z_{\text{noul}} / T) = \frac{1}{1 + \exp(-z_{\text{noul}} / T)}$$

    2. RLCD Temperature Calibration:
       Laya applies post-hoc temperature scaling fitted via Reinforcement Learning from Calibrated
       Decisions (RLCD) to ensure expected calibration error (ECE) satisfies:
       $$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right| < 0.03$$
       guaranteeing that posterior probabilities faithfully reflect real empirical risk.

Complexity:
    - Time Complexity: $O(1)$ definition lookup and validation.
    - Space Complexity: $O(1)$ static memory allocation (< 4 KB).
"""

from typing import Any, Dict, List, Optional


# Canonical definitions for the 4 fraud risk categories
TRIAGE_CATEGORY_CRITERIA: Dict[str, str] = {
    "Low": "Legitimate transaction pattern, normal graph topology, no cycles detected.",
    "Medium": "Elevated velocity or novel device association, but no circular laundering rings.",
    "High": "Connected to suspected mule cluster or bridge node with elevated centrality.",
    "Critical": "Active participant in temporal circular laundering ring (k=2..4) or device farm.",
}

# Canonical ordered list for the 5-point urgency scale (1 = routine, 5 = immediate)
URGENCY_SCORE_CRITERIA: List[str] = [
    "routine inquiry with zero anomalous topology",
    "standard monitoring with minor velocity increase",
    "elevated attention due to multi-hop clustering",
    "high priority with suspicious multi-hop flow",
    "immediate emergency requiring rapid intervention",
]

# Instructions for the freeze account binary noul head
FREEZE_ACCOUNT_INSTRUCTION: str = (
    "Should outgoing transfers from this account be provisionally frozen immediately due to active laundering patterns?"
)


def build_fraud_triage_questions(
    custom_choice_criteria: Optional[Dict[str, str]] = None,
    custom_urgency_criteria: Optional[List[str]] = None,
    custom_freeze_instruction: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    r"""
    Constructs the canonical typed questions dictionary for Laya's decision engine.

    Operational Purpose:
        Generates the question specifications formatted strictly in accordance with
        Laya's internal question schema contracts:
        - `type: "choice"`: Expects non-empty `instructions` and a `criteria` mapping {class_name: description}.
        - `type: "score"`: Expects non-empty `instructions` and a `criteria` ordered sequence of levels.
        - `type: "noul"`: Expects non-empty `instructions` evaluating a binary true/false proposition.

    Parameters:
        custom_choice_criteria: Optional override for risk category descriptions.
        custom_urgency_criteria: Optional override for urgency level descriptions.
        custom_freeze_instruction: Optional override for the freeze account question instruction.

    Returns:
        Dict[str, Dict[str, Any]]: Dictionary mapping question ID keys to question specifications.

    Complexity:
        - Time: $O(1)$ dictionary assembly.
        - Space: $O(1)$ memory allocation.
    """
    choice_crit = custom_choice_criteria if custom_choice_criteria is not None else TRIAGE_CATEGORY_CRITERIA
    score_crit = custom_urgency_criteria if custom_urgency_criteria is not None else URGENCY_SCORE_CRITERIA
    freeze_inst = custom_freeze_instruction if custom_freeze_instruction is not None else FREEZE_ACCOUNT_INSTRUCTION

    return {
        "triage_category": {
            "type": "choice",
            "instructions": (
                "What is the fraud risk triage category for this account based on its "
                "graph topology, centrality metrics, and velocity behaviors?"
            ),
            "criteria": choice_crit,
        },
        "urgency_score": {
            "type": "score",
            "instructions": (
                "What is the operational urgency for manual fraud analyst investigation from routine (1) to emergency (5)?"
            ),
            "criteria": score_crit,
        },
        "freeze_account": {
            "type": "noul",
            "instructions": freeze_inst,
        },
    }


# Singleton default questions configuration
TRIAGE_QUESTIONS: Dict[str, Dict[str, Any]] = build_fraud_triage_questions()


def validate_laya_questions(questions: Dict[str, Dict[str, Any]]) -> bool:
    r"""
    Validates that a question dictionary adheres strictly to Laya SDK schema specifications.

    Operational Purpose:
        Pre-flight sanity check guaranteeing that questions passed to `Router.predict`
        or `Agent.predict` will not trigger runtime validation errors or tokenization faults.

    Validation Rules:
        1. Must be a non-empty dictionary mapping string IDs to dictionary specifications.
        2. Every question must include `type` in `{'choice', 'score', 'noul'}`.
        3. Every question must include a non-empty string `instructions`.
        4. Choice questions must provide `criteria` as a Dict[str, str] with >= 2 distinct options.
        5. Score questions must provide `criteria` as a List[str] with >= 2 ordered levels.
        6. Noul questions require `instructions` and may optionally contain `criteria` or `labels`.

    Parameters:
        questions: Question dictionary to validate.

    Returns:
        bool: True if strictly valid.

    Raises:
        ValueError: If any structural contract invariant is violated.
        TypeError: If parameter types do not match expectations.

    Complexity:
        - Time: $O(K)$ where $K$ is the number of question specifications.
        - Space: $O(1)$ auxiliary memory.
    """
    if not isinstance(questions, dict) or not questions:
        raise ValueError("Questions specification must be a non-empty dictionary.")

    valid_types = {"choice", "score", "noul"}

    for qid, spec in questions.items():
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"Question ID '{qid}' must be a non-empty string.")
        if not isinstance(spec, dict):
            raise TypeError(f"Question '{qid}' specification must be a dictionary, got {type(spec).__name__}.")

        qtype = spec.get("type")
        if qtype not in valid_types:
            raise ValueError(f"Question '{qid}' has invalid type '{qtype}'. Must be one of {valid_types}.")

        instructions = spec.get("instructions")
        if not isinstance(instructions, str) or not instructions.strip():
            raise ValueError(f"Question '{qid}' must have non-empty string instructions.")

        if qtype == "choice":
            criteria = spec.get("criteria")
            if not isinstance(criteria, dict) or len(criteria) < 2:
                raise ValueError(
                    f"Choice question '{qid}' must have a dictionary 'criteria' with at least 2 options."
                )
            for opt_key, opt_desc in criteria.items():
                if not isinstance(opt_key, str) or not opt_key.strip():
                    raise ValueError(f"Choice question '{qid}' has invalid option key: {opt_key}")
                if not isinstance(opt_desc, str) or not opt_desc.strip():
                    raise ValueError(f"Choice question '{qid}' option '{opt_key}' must have non-empty description.")

        elif qtype == "score":
            criteria = spec.get("criteria")
            if not isinstance(criteria, (list, tuple)) or len(criteria) < 2:
                raise ValueError(
                    f"Score question '{qid}' must have a list 'criteria' with at least 2 ordered levels."
                )
            for idx, lvl in enumerate(criteria):
                if not isinstance(lvl, str) or not lvl.strip():
                    raise ValueError(f"Score question '{qid}' level index {idx} must be a non-empty string.")

        elif qtype == "noul":
            # Optional criteria: if present, must be dict with 'false' and 'true' or similar keys
            if "criteria" in spec and spec["criteria"] is not None:
                if not isinstance(spec["criteria"], dict):
                    raise ValueError(f"Noul question '{qid}' criteria must be a dictionary if provided.")

    return True

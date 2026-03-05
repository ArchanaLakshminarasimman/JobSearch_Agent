import ast
import pandas as pd
from typing import Dict, Tuple


def _parse_skills(value) -> list[str]:
    if pd.isna(value):
        return []
    text = str(value).strip()
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return [str(x).strip().lower() for x in parsed if str(x).strip()]
    except Exception:
        pass
    return [s.strip().lower() for s in text.split(",") if s.strip()]


def _location_match(job_location: str, preferred_locations: list[str]) -> bool:
    loc = (job_location or "").lower()
    if "remote" in loc:
        return True
    return any(p.lower() in loc for p in preferred_locations)


def filter_jobs(df: pd.DataFrame, candidate_profile: Dict) -> Tuple[pd.DataFrame, Dict]:
    """
    Required filters:
    1) location match or remote
    2) min skill matches >= K
    3) (experience filter) -- commented for now until new CSV includes years column
    """
    data = df.copy()

    data["title"] = data["title"].fillna("")
    data["company"] = data["company"].fillna("")
    data["location"] = data["location"].fillna("")
    data["skills"] = data["skills"].fillna("")
    data["description"] = data["description"].fillna("")
    data["skills_list"] = data["skills"].apply(_parse_skills)

    preferred_locations = candidate_profile.get("preferred_locations", [])
    candidate_skills = {s.lower() for s in candidate_profile.get("skills", [])}
    min_skill_matches_k = int(candidate_profile.get("min_skill_matches_k", 2))
    # candidate_years = int(candidate_profile.get("years_experience", 0))  # Uncomment later

    total_in = len(data)

    # 1) Location filter
    loc_mask = data["location"].apply(lambda loc: _location_match(loc, preferred_locations))
    data = data[loc_mask].copy()
    after_location = len(data)

    # 2) Skills filter
    data["skill_overlap_count"] = data["skills_list"].apply(
        lambda job_skills: len(candidate_skills.intersection(set(job_skills)))
    )
    data = data[data["skill_overlap_count"] >= min_skill_matches_k].copy()
    after_skills = len(data)

    # 3) Experience filter (COMMENTED FOR NOW)
    # Expected new CSV column: years_experience_required
    # data["years_experience_required"] = pd.to_numeric(
    #     data["years_experience_required"], errors="coerce"
    # )
    # exp_mask = data["years_experience_required"].isna() | (
    #     data["years_experience_required"] <= candidate_years
    # )
    # data = data[exp_mask].copy()
    # after_experience = len(data)

    trace = {
        "input_rows": total_in,
        "after_location_filter": after_location,
        "after_skill_filter": after_skills,
        # "after_experience_filter": after_experience,  # Uncomment later
        "filters_applied": [
            "location_match_or_remote",
            f"skill_overlap_count >= {min_skill_matches_k}",
            # "years_experience_required <= candidate_years",  # Uncomment later
        ],
    }

    return data.reset_index(drop=True), trace

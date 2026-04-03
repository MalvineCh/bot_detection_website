from typing import List

import pandas as pd


def validate_feature_compatibility(
    feature_frame: pd.DataFrame,
    expected_features: List[str],
) -> FeatureCompatibilityResult:
    """Проверяет совместимость сформированных признаков с ожидаемой схемой модели."""
    actual_columns = list(feature_frame.columns)
    missing_columns = [column for column in expected_features if column not in actual_columns]
    unexpected_columns = [column for column in actual_columns if column not in expected_features]
    order_matches = actual_columns == expected_features
    return FeatureCompatibilityResult(
        is_compatible=not missing_columns and not unexpected_columns and order_matches,
        missing_columns=missing_columns,
        unexpected_columns=unexpected_columns,
        order_matches=order_matches,
    )

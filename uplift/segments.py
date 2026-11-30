"""Uplift skorlarından 4 segmente ayırma.

Sure Thing / Lost Cause ayrımı uplift ile değil, baz olasılıkla (teklif
almadan satın alma olasılığı, p_control) yapılır.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def assign_segments(
    scores: pd.DataFrame,
    persuadable_uplift: float = config.PERSUADABLE_UPLIFT,
    dnd_uplift: float = config.DO_NOT_DISTURB_UPLIFT,
    sure_thing_baseline: float = config.SURE_THING_BASELINE,
) -> pd.Series:
    uplift = scores["uplift"].to_numpy()
    p_c = scores["p_control"].to_numpy()
    seg = np.select(
        [uplift >= persuadable_uplift, uplift <= dnd_uplift, p_c >= sure_thing_baseline],
        ["Persuadable", "Do Not Disturb", "Sure Thing"],
        default="Lost Cause",
    )
    return pd.Series(seg, index=scores.index, name="segment")

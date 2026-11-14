# Make paired handoffs the primary comparison

The study will use directional paired continuation differences at a handoff time of 1,000 agent decisions and a continuation horizon of 1,000 agent decisions as its primary outcome, conditional on source episodes reaching the handoff time. Repeated-switching episode returns are secondary because they also reflect changes in the states reached before subsequent handoffs.

Checkpoint selection, the standalone score-matching margin, and a separate practical switching-loss threshold will be fixed using calibration data before final evaluation. Separating calibration from final evaluation limits selection effects; separating the two thresholds distinguishes baseline similarity from meaningful handoff damage. Numerical thresholds and the statistical comparison family remain unresolved.

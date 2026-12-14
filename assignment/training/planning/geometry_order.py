"""Use the current tower to constrain the final decision of each completed tree."""

from pathlib import Path

import numpy as np

from assignment.training.planning.option_mcts import OptionMCTSAgent


def make_contact_mcts(checkpoint, device, *, trained_bundle=False, order=None, **kwargs):
    """Share the exact inference path between Stage 5 and the CPU image replay."""
    if trained_bundle:
        teacher = "random" if trained_bundle == "random" else "empso"
        folder = Path(checkpoint).parent
        kwargs.update(motion_profile=str(folder / "motion-profile.npz"),
                      option_outcome_model=str(folder / f"{teacher}-early.npz"),
                      fourth_placement_model=str(folder / f"{teacher}-high.npz"))
    if order is None:
        return OptionMCTSAgent(checkpoint, device, **kwargs)
    if order not in ("value", "robust", "opening", "later") or kwargs.get("rank_with_world") != "options":
        raise ValueError("An order comparison requires box ranking by the forecast tree")
    stage = order if order in ("opening", "later") else None
    fit = "value" if order == "value" else "robust"
    model = Path(__file__).resolve().parents[3] / f"docs/contact_planner/evaluation/order-{fit}.npy"
    return ValueOrderAgent(checkpoint, device, order_model=model, order_stage=stage, **kwargs)


class GeometryOrderAgent(OptionMCTSAgent):
    def choose_option(self, current):
        # Reuse the existing post-search hook at every box choice. No branch
        # values, rollout visits or proposal generators are modified.
        if self.first_box_model is not None:
            raise ValueError("Choose a single root selection rule")
        self.first_box_decided = False
        return super().choose_option(current)

    def first_box(self, boxes, means, incumbent):
        # The guide already chooses a widest support at ground level and
        # the shortest remaining object on a tower. The tree breaks ties.
        axis = 2 if self.guide.placed else 0
        measures = np.asarray([self.guide.boxes[i].size[axis] for i in boxes])
        best = measures.min() if axis == 2 else measures.max()
        eligible = np.abs(measures - best) < 1e-8
        default = boxes.index(self.guide.index)
        if not eligible[default]:
            raise ValueError("The default choice disagrees with the observed geometry")
        winner = int(np.argmax(np.where(eligible, means, -np.inf)))
        return boxes[winner] if means[winner] - means[default] >= .20 else boxes[default]


class ValueOrderAgent(GeometryOrderAgent):
    """Let a fitted comparison of complete orders veto a short-horizon switch."""

    def __init__(self, *args, order_model, order_stage=None, **kwargs):
        if order_stage not in (None, "opening", "later"):
            raise ValueError("Unknown stage for applying order comparisons")
        self.order_stage = order_stage
        self.order_weights = np.load(order_model, allow_pickle=False)
        if self.order_weights.shape != (43,) or not np.isfinite(self.order_weights).all():
            raise ValueError("Expected one finite coefficient for each order feature")
        super().__init__(*args, **kwargs)

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.completed_trees = 0

    def visual_inventory(self):
        return [(round(1000 * b.size[0]), round(1000 * b.size[2]), b.color) for b in self.guide.boxes]

    def first_box(self, boxes, means, incumbent):
        from assignment.training.planning.order_value import rank
        choice, self.order_advantages = rank(self.visual_inventory(), self.guide.placed, boxes, means,
                                             self.guide.index, self.order_weights)
        # Keep forecasts and random draws matched. Only the permission to
        # override the visual guide changes in the two partial ablations.
        stage = "opening" if self.completed_trees == 0 else "later"
        self.completed_trees += 1
        return choice if self.order_stage in (None, stage) else self.guide.index

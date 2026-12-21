"""SIT supervision, probability constraints, edge sparsity and view consistency."""
from __future__ import annotations
import torch


def masked_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


def weighted_focal_loss(prob, target, mask, positive_weight, gamma):
    p = prob.clamp(1e-6, 1 - 1e-6)
    values = (-positive_weight * target * (1 - p).pow(gamma) * p.log()
              - (1 - target) * p.pow(gamma) * torch.log1p(-p))
    return masked_mean(values, mask)


def masked_bce(logits, target, mask, positive_weight, gamma):
    """Weighted focal loss computed from logits."""
    return weighted_focal_loss(torch.sigmoid(logits), target, mask, positive_weight, gamma)


def masked_bernoulli_kl(p, q, mask):
    p, q = p.clamp(1e-6, 1 - 1e-6), q.clamp(1e-6, 1 - 1e-6)
    return masked_mean(p * torch.log(p / q) + (1 - p) * torch.log((1 - p) / (1 - q)), mask)


def consistency_loss(base, aug, mask, recovery_mask, ablation="none"):
    value = masked_bernoulli_kl(base["source_prob"], aug["source_prob"], mask)
    value = value + masked_bernoulli_kl(base["infected_prob"], aug["infected_prob"], mask)
    if ablation != "no_temporal_state":
        value = value + .5 * masked_bernoulli_kl(base["onset_prob"], aug["onset_prob"], mask)
        value = value + .5 * masked_bernoulli_kl(base["recovery_prob"], aug["recovery_prob"], recovery_mask)
    return value


def loss_components(output, batch, weights, args):
    mask = batch["mask"]
    normal = mask * (1 - batch["source_y"])
    tasks = [("S", "source_prob", "source_y", mask, "source"),
             ("I", "infected_prob", "infected_y", normal, "infected"),
             ("O", "onset_prob", "onset_y", batch["onset_mask"], "onset"),
             ("R", "recovery_prob", "recovery_y", batch["recovery_mask"], "recovery")]
    terms = {"L_" + name: weighted_focal_loss(output[key], batch[label], valid,
                                             weights[weight], args.focal_gamma)
             for name, key, label, valid, weight in tasks}
    if getattr(args, "ablation", "none") == "no_temporal_state":
        terms["L_O"], terms["L_R"] = terms["L_O"] * 0, terms["L_R"] * 0
    terms["L_SIT"] = (terms["L_S"] + terms["L_I"] + args.onset_weight * terms["L_O"]
                      + args.recovery_weight * terms["L_R"])
    terms["L_Brier"] = masked_mean((output["infected_prob"] - batch["infected_y"]).square(), normal)
    terms["L_excl"] = masked_mean(output["source_prob"] * output["infected_prob"], mask)
    edges = output.get("adjacency", batch["adj"])
    terms["L_sparse"] = masked_mean(torch.maximum(output["alpha_hist"], output["alpha_cur"]), edges)
    terms["L_view"] = (terms["L_SIT"] + args.calibration_weight * terms["L_Brier"]
                       + args.exclusivity_weight * terms["L_excl"] + args.sparsity_weight * terms["L_sparse"])
    return terms


def loss_fn(output, batch, weights, args):
    return loss_components(output, batch, weights, args)["L_view"]


def joint_loss(base, aug, batch, weights, args):
    """Both views are supervised even when the consistency coefficient is zero."""
    return (.5 * (loss_fn(base, batch, weights, args) + loss_fn(aug, batch, weights, args))
            + args.consistency_weight * consistency_loss(base, aug, batch["mask"],
                                                         batch["recovery_mask"], args.ablation))

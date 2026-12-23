from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp, softmax
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class CDAPAConfig:
    seed: int = 1001
    healthy_class: int = 0
    healthy_reference_mass: float = 0.50
    clusters: int = 32
    consensus_threshold: float = 0.80
    healthy_threshold: float = 0.90
    max_extra_healthy_prototypes: int = 3
    virtual_displacement: float = 0.50
    entropy: float = 0.05
    relaxation: float = 0.92
    temperature: float = 0.10
    soft_loss_weight: float = 0.25
    learning_rate: float = 5e-5
    steps_per_stage: int = 120
    refresh_interval: int = 20
    unlabeled_batch_size: int = 24
    feature_batch_size: int = 64
    prototype_momentum: float = 0.80
    gradient_clip: float = 5.0


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def semi_relaxed_sinkhorn(
    scores: np.ndarray,
    prior: np.ndarray,
    entropy: float = 0.05,
    relaxation: float = 0.92,
    max_iterations: int = 1000,
    tolerance: float = 1e-9,
) -> np.ndarray:
    log_kernel = np.asarray(scores, dtype=np.float64) / entropy
    log_mass = np.log(len(scores) * prior)
    v = np.zeros(len(prior), dtype=np.float64)
    for _ in range(max_iterations):
        u = -logsumexp(log_kernel + v[None, :], axis=1)
        updated = relaxation * (log_mass - logsumexp(log_kernel + u[:, None], axis=0))
        change = np.max(np.abs(updated - v))
        v = updated
        if change < tolerance:
            break
    u = -logsumexp(log_kernel + v[None, :], axis=1)
    return np.exp(log_kernel + u[:, None] + v[None, :])


def _clusters(x: np.ndarray, cfg: CDAPAConfig) -> list[np.ndarray]:
    with threadpool_limits(limits=6):
        membership = MiniBatchKMeans(
            n_clusters=min(cfg.clusters, len(x)),
            random_state=cfg.seed,
            batch_size=2048,
            n_init=3,
            max_iter=100,
            max_no_improvement=20,
        ).fit_predict(x)
    return [np.flatnonzero(membership == k) for k in np.unique(membership)]


def _column_weights(groups: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, int]:
    _, inverse, counts = np.unique(groups[indices], return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse], len(counts)


def _representative(
    features: np.ndarray, indices: np.ndarray, weights: np.ndarray
) -> tuple[int, np.ndarray]:
    points = features[indices]
    center = np.average(points, axis=0, weights=weights)
    representative = indices[np.argmin(np.square(points - center).sum(axis=1))]
    return int(representative), center


def _squared_distances(x: np.ndarray) -> np.ndarray:
    return np.square(x[:, None] - x[None, :]).sum(axis=-1)


def _initial_queries(
    source: np.ndarray,
    calibrated: np.ndarray,
    source_prob: np.ndarray,
    calibrated_prob: np.ndarray,
    groups: np.ndarray,
    cfg: CDAPAConfig,
) -> np.ndarray:
    joint = np.concatenate((source, calibrated), axis=1)
    members = _clusters(joint, cfg)
    class_count = source_prob.shape[1]
    if len(members) < class_count:
        raise ValueError("The first query round requires at least one candidate group per class.")
    centers, ps, pt = [], [], []
    for indices in members:
        weights, _ = _column_weights(groups, indices)
        centers.append(_representative(joint, indices, weights)[1])
        ps.append(np.average(source_prob[indices], axis=0, weights=weights))
        pt.append(np.average(calibrated_prob[indices], axis=0, weights=weights))
    centers, ps, pt = np.asarray(centers), np.asarray(ps), np.asarray(pt)
    d_source = _squared_distances(centers[:, :source.shape[1]])
    d_calibrated = _squared_distances(centers[:, source.shape[1]:])
    np.fill_diagonal(d_source, np.inf)
    np.fill_diagonal(d_calibrated, np.inf)
    near_source = np.argsort(d_source, axis=1)[:, :3]
    near_calibrated = np.argsort(d_calibrated, axis=1)[:, :3]
    classes = ps.argmax(axis=1)
    consensus = (
        (classes == pt.argmax(axis=1))
        & (ps.max(axis=1) >= cfg.consensus_threshold)
        & (pt.max(axis=1) >= cfg.consensus_threshold)
    )
    edges = [
        (d_source[i, j] + d_calibrated[i, j], i, j)
        for i in range(len(members))
        for j in range(i + 1, len(members))
        if consensus[i] and consensus[j] and classes[i] == classes[j]
        and i in near_source[j] and j in near_source[i]
        and i in near_calibrated[j] and j in near_calibrated[i]
    ]
    parents = list(range(len(members)))

    def root(i: int) -> int:
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    group_count = len(members)
    for _, i, j in sorted(edges):
        a, b = root(i), root(j)
        if a != b and group_count > class_count + 2:
            parents[b] = a
            group_count -= 1
    merged: dict[int, list[np.ndarray]] = {}
    for i, members_i in enumerate(members):
        merged.setdefault(root(i), []).append(members_i)

    candidates, support, mass, stability = [], [], [], []
    k = min(32, len(joint))
    for members_i in merged.values():
        indices = np.concatenate(members_i)
        weights, count = _column_weights(groups, indices)
        medoid, _ = _representative(joint, indices, weights)
        ps_i = np.average(source_prob[indices], axis=0, weights=weights)
        pt_i = np.average(calibrated_prob[indices], axis=0, weights=weights)
        p = np.sqrt(ps_i * pt_i)
        a = set(np.argpartition(-(source @ source[medoid]), k - 1)[:k])
        b = set(np.argpartition(-(calibrated @ calibrated[medoid]), k - 1)[:k])
        candidates.append(medoid)
        support.append(p / max(p.sum(), 1e-12))
        mass.append(count)
        stability.append((1 + len(a & b) / len(a | b)) / 2)

    candidates, support = np.asarray(candidates), np.asarray(support)
    dist = _squared_distances(joint[candidates])
    nonzero = dist[dist > 0]
    scale = max(float(np.median(nonzero)), 1e-8) if len(nonzero) else 1e-8
    weighted = np.asarray(mass, dtype=float)[:, None] * support
    coverage = (np.exp(-dist / scale) @ weighted) / np.maximum(weighted.sum(axis=0), 1e-12)
    alternatives = np.stack(
        [np.delete(support, c, axis=1).max(axis=1) for c in range(class_count)], axis=1
    )
    competition = support / (support + alternatives + 1e-12)
    score = support * competition * coverage * np.asarray(stability)[:, None]
    _, selected = linear_sum_assignment(-np.log(score.T + 1e-12))
    return candidates[selected]


def _healthy_candidates(
    joint: np.ndarray, ps: np.ndarray, pt: np.ndarray, groups: np.ndarray,
    ids: np.ndarray, labels: np.ndarray, cfg: CDAPAConfig,
) -> np.ndarray:
    healthy = cfg.healthy_class
    selected = ids[labels == healthy].tolist()
    if not selected:
        return np.empty(0, dtype=int)
    candidates = []
    for indices in _clusters(joint, cfg):
        if np.intersect1d(indices, ids[labels != healthy]).size:
            continue
        weights, _ = _column_weights(groups, indices)
        a = np.average(ps[indices], axis=0, weights=weights)
        b = np.average(pt[indices], axis=0, weights=weights)
        if a.argmax() == b.argmax() == healthy and min(a[healthy], b[healthy]) >= cfg.healthy_threshold:
            candidates.append(_representative(joint, indices, weights)[0])
    candidates = [i for i in candidates if i not in selected]
    extra = []
    while candidates and len(extra) < cfg.max_extra_healthy_prototypes:
        distance = np.square(joint[candidates, None] - joint[selected][None]).sum(axis=2)
        i = candidates.pop(int(distance.min(axis=1).argmax()))
        selected.append(i)
        extra.append(i)
    return np.asarray(extra, dtype=int)


class CDAPA:
    def __init__(
        self,
        model: nn.Module,
        classifier: nn.Linear,
        projection: nn.Module,
        attention: nn.Module,
        config: CDAPAConfig = CDAPAConfig(),
    ) -> None:
        self.model = model
        self.classifier = classifier
        self.projection = projection
        self.attention = attention
        self.config = config
        self.device = classifier.weight.device
        weights = classifier.weight.detach().cpu().float().numpy()
        self.source_directions = normalize(weights - weights.mean(axis=0, keepdims=True))
        self.class_count = len(weights)
        h = config.healthy_class
        if self.class_count < 2 or not 0 <= h < self.class_count:
            raise ValueError("Expected at least two classes and a valid healthy-class index.")
        if not 0 < config.healthy_reference_mass < 1:
            raise ValueError("The healthy reference mass must be between zero and one.")
        self.prior = np.full(self.class_count, (1 - config.healthy_reference_mass) / (self.class_count - 1))
        self.prior[h] = config.healthy_reference_mass
        self.prototypes_: np.ndarray | None = None

    def _forward_features(self, inputs: Tensor) -> Tensor:
        captured = []

        def capture(_module, args):
            captured.append(args[0])

        handle = self.classifier.register_forward_pre_hook(capture)
        try:
            self.model(inputs.to(self.device))
        finally:
            handle.remove()
        if len(captured) != 1 or captured[0].ndim != 2:
            raise ValueError("The model must call its classifier once on a batch of feature vectors.")
        return F.normalize(captured[0], dim=1)

    @torch.no_grad()
    def _extract(self, batch: Callable[[np.ndarray], Tensor], size: int) -> np.ndarray:
        self.model.eval()
        step = self.config.feature_batch_size
        return np.concatenate([
            self._forward_features(batch(np.arange(start, min(start + step, size))))
            .cpu().float().numpy()
            for start in range(0, size, step)
        ])

    def _bank(
        self, features: np.ndarray, ids: np.ndarray, labels: np.ndarray, extra: np.ndarray
    ) -> np.ndarray:
        w = self.source_directions
        healthy = self.config.healthy_class
        known = np.unique(labels)
        missing = np.setdiff1d(np.arange(self.class_count), known)
        p = np.empty_like(w)
        for c in known:
            empirical = normalize(features[ids[labels == c]].mean(axis=0))
            p[c] = normalize(0.3 * w[c] + 0.7 * empirical)
        if len(missing):
            donors = known[known != healthy]
            donors = donors if len(donors) else known
            affinity = softmax(w[missing] @ w[donors].T / 0.1, axis=1)
            p[missing] = normalize(
                w[missing] + self.config.virtual_displacement * (affinity @ (p[donors] - w[donors]))
            )
        extra = np.concatenate((ids[labels == healthy], extra))
        return np.concatenate((p, normalize(0.3 * w[healthy] + 0.7 * features[extra])))

    def _scores(self, features: Tensor, bank: np.ndarray) -> Tensor:
        p = torch.as_tensor(bank, dtype=features.dtype, device=features.device)
        score = features @ p[:self.class_count].T
        if len(p) == self.class_count:
            return score
        healthy = self.config.healthy_class
        best = torch.maximum(score[:, healthy], (features @ p[self.class_count:].T).max(dim=1).values)
        return torch.cat((score[:, :healthy], best[:, None], score[:, healthy + 1:]), dim=1)

    def _numpy_scores(self, features: np.ndarray, bank: np.ndarray) -> np.ndarray:
        h = self.config.healthy_class
        score = features @ bank[:self.class_count].T
        if len(bank) > self.class_count:
            score[:, h] = np.maximum(score[:, h], (features @ bank[self.class_count:].T).max(axis=1))
        return score

    def _feedback(self, features, bank, groups, ids, labels) -> np.ndarray:
        candidates = []
        for indices in _clusters(features, self.config):
            if not np.intersect1d(indices, ids).size:
                weights, _ = _column_weights(groups, indices)
                candidates.append(_representative(features, indices, weights)[0])
        if len(candidates) < 2:
            raise ValueError("Feedback requires two unqueried cluster representatives.")
        candidates = np.asarray(candidates)
        p = softmax(self._numpy_scores(features[candidates], bank) / self.config.temperature, axis=1)
        uncertainty = 1 - p[:, np.unique(labels)].max(axis=1)
        used = ids.tolist()
        remaining = list(range(len(candidates)))
        for _ in range(2):
            novelty = np.maximum(0, 1 - features[candidates[remaining]] @ features[used].T).min(axis=1)
            pos = int(np.argmax(novelty * uncertainty[remaining]))
            used.append(int(candidates[remaining.pop(pos)]))
        return np.asarray(used[-2:], dtype=int)

    def _training_mode(self) -> None:
        self.model.train()
        for module in self.model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()

    def _fit_stage(self, batch, features, ids, labels, extra):
        cfg = self.config
        rng = np.random.RandomState(cfg.seed)
        torch.manual_seed(cfg.seed)
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable, lr=cfg.learning_rate)
        unqueried = np.setdiff1d(np.arange(len(features)), ids)
        seen = np.unique(labels)
        seen_index = torch.as_tensor(seen, device=self.device)
        targets = torch.as_tensor(np.searchsorted(seen, labels), device=self.device)
        counts = np.bincount(labels, minlength=self.class_count)
        sample_weights = 1 / counts[labels]
        sample_weights = torch.as_tensor(sample_weights / sample_weights.sum(), dtype=torch.float32, device=self.device)
        class_weights = self.prior ** -0.2
        class_weights = torch.as_tensor(class_weights / class_weights.mean(), dtype=torch.float32, device=self.device)
        bank = self._bank(features, ids, labels, extra)

        def assignments() -> Tensor:
            q = semi_relaxed_sinkhorn(self._numpy_scores(features[unqueried], bank), self.prior, cfg.entropy, cfg.relaxation)
            return torch.as_tensor(q, dtype=torch.float32, device=self.device)

        q = assignments()
        anchors = batch(ids)
        self._training_mode()
        for step in range(1, cfg.steps_per_stage + 1):
            loc = rng.choice(len(unqueried), size=min(cfg.unlabeled_batch_size, len(unqueried)), replace=False)
            inputs = torch.cat((anchors, batch(unqueried[loc])), dim=0)
            optimizer.zero_grad(set_to_none=True)
            logits = self._scores(self._forward_features(inputs), bank) / cfg.temperature
            observed = logits[:len(ids)].index_select(1, seen_index)
            real_loss = (sample_weights * F.cross_entropy(observed, targets, reduction="none")).sum()
            soft = q[loc.tolist()]
            per_sample = -(soft * class_weights * F.log_softmax(logits[len(ids):], dim=1)).sum(dim=1)
            soft_loss = (soft.max(dim=1).values.square() * per_sample).mean()
            (real_loss + cfg.soft_loss_weight * soft_loss).backward()
            nn.utils.clip_grad_norm_(trainable, cfg.gradient_clip)
            optimizer.step()
            if step % cfg.refresh_interval == 0 or step == cfg.steps_per_stage:
                features = self._extract(batch, len(features))
                new_bank = self._bank(features, ids, labels, extra)
                bank = normalize(cfg.prototype_momentum * bank + (1 - cfg.prototype_momentum) * new_bank)
                q = assignments()
                self._training_mode()
        self.model.eval()
        return features, bank

    def fit(
        self,
        batch: Callable[[np.ndarray], Tensor],
        query_labels: Callable[[np.ndarray], np.ndarray],
        acquisition_ids: np.ndarray,
        source_features: np.ndarray,
        calibrated_features: np.ndarray,
        source_logits: np.ndarray,
        calibrated_logits: np.ndarray,
    ) -> "CDAPA":
        cfg = self.config
        groups = np.asarray(acquisition_ids)
        a = normalize(np.asarray(source_features, dtype=np.float32))
        b = normalize(np.asarray(calibrated_features, dtype=np.float32))
        n = len(a)
        if a.shape != b.shape or a.ndim != 2 or a.shape[1] != self.source_directions.shape[1]:
            raise ValueError("Feature views must match the classifier input dimension.")
        if groups.shape != (n,) or n < self.class_count + 3:
            raise ValueError("Provide an acquisition ID for each training window and enough windows for the query budget.")
        ps, pt = softmax(source_logits, axis=1), softmax(calibrated_logits, axis=1)
        if ps.shape != pt.shape or ps.shape != (n, self.class_count):
            raise ValueError("Logits must have one score per class for every training window.")

        def query(ids: np.ndarray) -> np.ndarray:
            values = np.asarray(query_labels(ids.copy()))
            if (values.shape != ids.shape or not np.issubdtype(values.dtype, np.integer)
                    or np.any((values < 0) | (values >= self.class_count))):
                raise ValueError("Return exactly one integer class ID for each nominated window.")
            return values.astype(np.int64)

        self.model.requires_grad_(False)
        self.projection.requires_grad_(True)
        self.attention.requires_grad_(True)
        self.classifier.requires_grad_(False)
        for module in self.model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.requires_grad_(False)
        ids = _initial_queries(a, b, ps, pt, groups, cfg)
        labels = query(ids)
        extra = _healthy_candidates(np.concatenate((a, b), axis=1), ps, pt, groups, ids, labels, cfg)
        features, bank = self._fit_stage(batch, b, ids, labels, extra)
        feedback = self._feedback(features, bank, groups, ids, labels)
        labels = np.concatenate((labels, query(feedback)))
        ids = np.concatenate((ids, feedback))
        _, self.prototypes_ = self._fit_stage(batch, features, ids, labels, extra)
        self.queried_indices_ = ids
        self.queried_labels_ = labels
        return self

    @torch.no_grad()
    def predict_scores(self, inputs: Tensor) -> Tensor:
        if self.prototypes_ is None:
            raise RuntimeError("Call fit before prediction.")
        self.model.eval()
        return self._scores(self._forward_features(inputs), self.prototypes_)

    def predict(self, inputs: Tensor) -> Tensor:
        return self.predict_scores(inputs).argmax(dim=1)

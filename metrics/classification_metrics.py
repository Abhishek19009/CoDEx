import numpy as np
from torchmetrics import Metric


class ClassificationMetric(Metric):
    """
    Computes Average Accuracy (acc) and per-class Mean Accuracy (macc)
    for image classification datasets such as FMoW (62 land-use classes).
    """

    def __init__(self, num_classes=62, class_names=None, ignore_index=None):
        super().__init__()
        self.num_classes = num_classes
        self.class_names = class_names
        self.ignore_index = ignore_index
        self.conf_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred, gt):
        """
        Args:
            pred: (B,) predicted class indices
            gt: (B,) ground-truth class indices
        """
        pred_np = pred.detach().view(-1).long().cpu().numpy()
        gt_np = gt.detach().view(-1).long().cpu().numpy()

        mask = (gt_np >= 0) & (gt_np < self.num_classes)
        if self.ignore_index is not None:
            mask = mask & (gt_np != self.ignore_index)

        if np.any(mask):
            self.conf_matrix += np.bincount(
                self.num_classes * gt_np[mask] + pred_np[mask],
                minlength=self.num_classes ** 2,
            ).reshape(self.num_classes, self.num_classes)

    def compute(self):
        conf_mat = self.conf_matrix
        total = conf_mat.sum()
        acc = (np.diag(conf_mat).sum() / total * 100.0) if total > 0 else 0.0

        row_sums = np.sum(conf_mat, axis=1)
        valid_classes = row_sums > 0
        if np.any(valid_classes):
            per_class_acc = np.divide(
                np.diag(conf_mat),
                row_sums,
                out=np.zeros_like(row_sums, dtype=np.float64),
                where=valid_classes,
            )
            macc = float(np.mean(per_class_acc[valid_classes]) * 100.0)
        else:
            macc = 0.0

        self.conf_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        return {
            "acc": float(acc),
            "macc": float(macc),
        }

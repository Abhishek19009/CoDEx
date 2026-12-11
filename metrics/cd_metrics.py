import numpy as np
from torchmetrics import Metric


class ChangeDetectionMetric(Metric):
    """
    Computes binary change-detection metrics (F1 on change class, precision, recall,
    overall accuracy, and mIoU) for datasets such as OSCD-3 ch.
    """

    def __init__(self, num_classes=2, class_names=None, ignore_index=None):
        super().__init__()
        self.num_classes = num_classes
        self.class_names = class_names or ["no_change", "change"]
        self.ignore_index = ignore_index
        self.conf_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred, gt):
        """
        Args:
            pred: (B, T, H, W) or (B, H, W) predicted binary class indices in {0, 1}
            gt: (B, T, H, W) or (B, H, W) ground-truth binary class indices in {0, 1}
        """
        pred_np = pred.detach().reshape(-1).long().cpu().numpy()
        gt_np = gt.detach().reshape(-1).long().cpu().numpy()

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

        # Positive (change) class = index 1
        tp = float(conf_mat[1, 1]) if self.num_classes > 1 else 0.0
        fp = float(conf_mat[0, 1]) if self.num_classes > 1 else 0.0
        fn = float(conf_mat[1, 0]) if self.num_classes > 1 else 0.0

        precision = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
        recall = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * tp / (2.0 * tp + fp + fn) * 100.0) if (2.0 * tp + fp + fn) > 0 else 0.0

        den_iou = np.sum(conf_mat, axis=1) + np.sum(conf_mat, axis=0) - np.diag(conf_mat)
        per_class_iou = np.divide(
            np.diag(conf_mat),
            den_iou,
            out=np.zeros_like(den_iou, dtype=np.float64),
            where=den_iou != 0,
        )
        miou = float(np.nanmean(per_class_iou) * 100.0)

        self.conf_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        output = {
            "f1": float(f1),
            "precision": float(precision),
            "recall": float(recall),
            "acc": float(acc),
            "miou": float(miou),
        }
        for class_id, class_name in enumerate(self.class_names[: self.num_classes]):
            output[class_name] = float(per_class_iou[class_id] * 100.0)
        return output

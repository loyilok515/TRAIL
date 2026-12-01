"""Crown delineation: R2b (detectron2 Mask R-CNN R-101 fine-tuned on the RGB composite), score cut-off inside the model,
then overlap removal."""
import json
from pathlib import Path

from .postprocess import clean_masks


class CrownDetector:
    def __init__(self, model_dir, threshold=None, proposals=300, device="cuda", detections=100):
        from detectron2.config import CfgNode
        from detectron2.engine import DefaultPredictor
        model_dir = Path(model_dir)
        info = json.loads((model_dir / "model.json").read_text())
        self.threshold = float(threshold if threshold is not None else info["threshold"])
        cfg = CfgNode(CfgNode.load_yaml_with_base(str(model_dir / "config.yaml"), allow_unsafe=True))
        cfg.MODEL.WEIGHTS, cfg.MODEL.DEVICE = str(model_dir / "model.pth"), device
        cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MAX_SIZE_TEST = 640, 4000
        cfg.MODEL.RPN.POST_NMS_TOPK_TEST = proposals
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = self.threshold
        cfg.TEST.DETECTIONS_PER_IMAGE = detections
        self.predictor = DefaultPredictor(cfg)
        self.info = info

    def detect(self, bgr):
        """Raw instances (on the CPU) for one BGR uint8 frame."""
        return self.predictor(bgr)["instances"].to("cpu")

    @staticmethod
    def clean(inst):
        """Overlap removal: (scores, [(y0, y1, x0, x1, mask in box)])."""
        if len(inst) == 0:
            return [], []
        idx, kept = clean_masks(inst.pred_masks.numpy(), inst.scores.numpy())
        return [float(inst.scores[i]) for i in idx], kept

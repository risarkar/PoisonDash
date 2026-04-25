import torch
import torch.nn as nn
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

class FeatureExtractor:
    def __init__(self, model, device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.model.eval()
        # Remove classification head to get embeddings
        self.backbone = nn.Sequential(*list(self.model.children())[:-1])

    def get_embeddings(self, dataloader):
        embeddings = []
        with torch.no_grad():
            for batch in dataloader:
                # batch can be (imgs, labels) or (imgs, labels, idx)
                imgs = batch[0]
                imgs = imgs.to(self.device)
                feat = self.backbone(imgs)
                embeddings.append(feat.cpu().numpy().reshape(feat.size(0), -1))
        return np.concatenate(embeddings, axis=0)

class DetectionEngine:
    def __init__(self, model, device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.extractor = FeatureExtractor(model, self.device)
        self.k = 5

    def run_detection_pipeline(self, dataset, ground_truth_mask, suspect_ratio):
        # 1. Get Embeddings (use smaller batch size to reduce GPU memory)
        loader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)
        embeddings = self.extractor.get_embeddings(loader)

        # 2. Anomaly Scoring (k-NN distance)
        nn = NearestNeighbors(n_neighbors=self.k).fit(embeddings)
        distances, _ = nn.kneighbors(embeddings)
        scores = np.mean(distances, axis=1)

        # 3. Flag Suspects
        num_suspects = int(len(scores) * suspect_ratio)
        suspect_indices = np.argsort(scores)[-num_suspects:]
        predictions = np.zeros_like(scores)
        predictions[suspect_indices] = 1

        # 4. Metrics
        return {
            "metrics": {
                "precision": precision_score(ground_truth_mask, predictions, zero_division=0),
                "recall": recall_score(ground_truth_mask, predictions, zero_division=0),
                "f1": f1_score(ground_truth_mask, predictions, zero_division=0)
            },
            "confusion_matrix": confusion_matrix(ground_truth_mask, predictions, labels=[0, 1]),
            "embeddings": embeddings,
            "predictions": predictions,
            "ground_truth": ground_truth_mask
        }
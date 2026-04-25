from engine.models import ModelLoader
from engine.attacks import AttackFactory
from engine.detection import DetectionEngine
from engine.dataset_adapter import DatasetAdapter, PoisonDashDataset
import torch

class PoisonDashEngine:
    def __init__(self, model_name):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ModelLoader.load(model_name).to(self.device)
        self.model.eval()

    def run_full_experiment(self, dataset_path, attack_type, poison_ratio, suspect_ratio, attack_kwargs):
        # 1. Adapt Dataset
        adapter = DatasetAdapter()
        dataset = adapter.adapt(dataset_path)
        
        # Create DataLoader for the attack (batch for streaming, not for optimization)
        attack_loader = torch.utils.data.DataLoader(
            dataset, 
            batch_size=64, 
            shuffle=False,  # deterministic order for index tracking
            num_workers=0
        )

        # 2. Attack (runs on GPU, with sampling limit to avoid OOM)
        attack_tool = AttackFactory.get_attack(attack_type)
        # Pass max_train_samples to limit GPU memory usage during trigger optimization
        attack_kwargs['max_train_samples'] = attack_kwargs.get('max_train_samples', 500)
        p_imgs, p_labels, p_mask = attack_tool.generate(
            attack_loader, poison_ratio, 
            model=self.model, device=self.device, **attack_kwargs
        )

        # 3. Build poisoned dataset from result tensors
        poisoned_dataset = PoisonDashDataset(
            images=p_imgs,
            labels=p_labels,
            transform=dataset.transform
        )

        # 4. Detect (run on GPU with smaller batch size)
        detector = DetectionEngine(self.model, device=self.device)
        results = detector.run_detection_pipeline(poisoned_dataset, p_mask, suspect_ratio)
        
        adapter.cleanup()
        return results
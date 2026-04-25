import torch
import torch.nn as nn
import numpy as np

class BaseAttack:
    def generate(self, dataloader, poison_ratio, model=None, device='cuda', **kwargs):
        raise NotImplementedError

class NarcissusAttack(BaseAttack):
    """Clean-Label Poisoning: learns trigger on GPU subset, applies to all targets on CPU."""
    def generate(self, dataloader, poison_ratio, model=None, device='cuda', **kwargs):
        if model is None:
            raise ValueError("Narcissus requires a model.")
        
        target_class = kwargs.get('target_class', 1)
        epsilon = kwargs.get('epsilon', 0.03)
        max_train_samples = kwargs.get('max_train_samples', 500)  # GPU memory limit
        
        device = torch.device(device)
        model = model.to(device)
        model.eval()
        criterion = nn.CrossEntropyLoss()
        
        # Collect all target and non-target samples on CPU
        target_imgs_list = []
        target_idxs_list = []
        non_target_imgs_list = []
        non_target_lbls_list = []
        non_target_idxs_list = []
        
        with torch.no_grad():
            for imgs, lbls, idxs in dataloader:
                mask = (lbls == target_class)
                if mask.any():
                    target_imgs_list.append(imgs[mask].cpu())
                    target_idxs_list.append(idxs[mask].numpy())
                non_mask = ~mask
                if non_mask.any():
                    non_target_imgs_list.append(imgs[non_mask].cpu())
                    non_target_lbls_list.append(lbls[non_mask].cpu())
                    non_target_idxs_list.append(idxs[non_mask].numpy())
        
        if not target_imgs_list:
            raise ValueError(f"No images found for target class {target_class}")
        
        target_imgs_cpu = torch.cat(target_imgs_list)
        target_idxs_cpu = np.concatenate(target_idxs_list)
        non_target_imgs_cpu = torch.cat(non_target_imgs_list) if non_target_imgs_list else torch.zeros(0, *target_imgs_cpu.shape[1:])
        non_target_lbls_cpu = torch.cat(non_target_lbls_list) if non_target_lbls_list else torch.zeros(0, dtype=torch.long)
        non_target_idxs_cpu = np.concatenate(non_target_idxs_list) if non_target_idxs_list else np.array([], dtype=int)
        
        num_target_total = len(target_imgs_cpu)
        num_to_poison = max(1, int(num_target_total * poison_ratio))
        
        # Subset of target images for trigger learning (loaded to GPU)
        subset_size = min(max_train_samples, num_target_total)
        train_subset = target_imgs_cpu[:subset_size].to(device).clone().requires_grad_(True)
        train_labels = torch.full((subset_size,), target_class, dtype=torch.long, device=device)
        
        optimizer = torch.optim.Adam([train_subset], lr=0.01)
        
        for _ in range(10):
            optimizer.zero_grad()
            outputs = model(train_subset)
            loss_target = criterion(outputs, train_labels)
            loss_dist = torch.norm(train_subset - target_imgs_cpu[:subset_size].to(device), p=2)
            total_loss = loss_target + (0.1 * loss_dist)
            total_loss.backward()
            optimizer.step()
            
            with torch.no_grad():
                diff = train_subset - target_imgs_cpu[:subset_size].to(device)
                diff.clamp_(-epsilon, epsilon)
                train_subset = target_imgs_cpu[:subset_size].to(device) + diff
                train_subset.requires_grad_(True)
        
        # Compute universal trigger on CPU
        with torch.no_grad():
            trigger = (train_subset.detach().cpu() - target_imgs_cpu[:subset_size]).mean(dim=0, keepdim=True)
        
        # Apply trigger to ALL target images (CPU)
        poisoned_all_target = torch.clamp(target_imgs_cpu + trigger, 0, 1)
        
        # Combine poisoned target + non-target
        final_imgs = torch.cat([poisoned_all_target, non_target_imgs_cpu], dim=0).cpu()
        final_lbls = torch.cat([torch.full((num_target_total,), target_class, dtype=torch.long), non_target_lbls_cpu], dim=0).cpu()
        final_indices = np.concatenate([target_idxs_cpu, non_target_idxs_cpu])
        
        # Build poison mask: first num_to_poison target samples are poisoned
        full_poison_mask = np.zeros(len(final_indices), dtype=bool)
        poisoned_global_indices = target_idxs_cpu[:num_to_poison]
        poisoned_positions = np.where(np.isin(final_indices, poisoned_global_indices))[0]
        full_poison_mask[poisoned_positions] = True
        
        # cleanup
        del train_subset, optimizer, trigger
        torch.cuda.empty_cache()
        
        return final_imgs, final_lbls, full_poison_mask

class AttackFactory:
    _map = {"narcissus": NarcissusAttack}
    @staticmethod
    def get_attack(name):
        if name.lower() not in AttackFactory._map:
            raise ValueError(f"Attack {name} not implemented.")
        return AttackFactory._map[name.lower()]()
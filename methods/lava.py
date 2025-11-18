import torch
import torch.nn as nn
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from utils.toolkit import count_parameters
import logging
import numpy as np
from tqdm import tqdm
from sklearn.cluster import KMeans

from methods.base import BaseLearner
from utils.toolkit import tensor2numpy, accuracy_domain
from models.lavanet import LavaNet

from torch.optim import AdamW

from utils.loss_utils import structure_loss

from torch.utils.data import DataLoader
import time

def _params_by_name(model, include_substrings, exclude_substrings=None):
    include_substrings = include_substrings or []
    exclude_substrings = exclude_substrings or []
    total = 0
    for n, p in model.named_parameters():
        if any(s in n for s in include_substrings) and not any(s in n for s in exclude_substrings):
            total += p.numel()
    return int(total)

def assign_learning_rate(param_group, new_lr):
    param_group["lr"] = new_lr


def _warmup_lr(base_lr, warmup_length, step):
    return base_lr * (step + 1) / warmup_length

def cosine_lr(optimizer, base_lrs, warmup_length, steps, min_lr=1e-5):
    if not isinstance(base_lrs, list):
        base_lrs = [base_lrs for _ in optimizer.param_groups]
    assert len(base_lrs) == len(optimizer.param_groups)

    def _lr_adjuster(step):
        for param_group, base_lr in zip(optimizer.param_groups, base_lrs):
            if step < warmup_length:
                lr = _warmup_lr(base_lr, warmup_length, step)
            else:
                e = step - warmup_length
                es = steps - warmup_length
                lr = min_lr + 0.5 * (1 + np.cos(np.pi * e / es)) * (base_lr - min_lr)
            assign_learning_rate(param_group, lr)

    return _lr_adjuster

class AverageMeter:
    """Compute and store the average and current value."""
    def __init__(self):
        self.reset()
        
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class LAVA(BaseLearner):

    def __init__(self, args):
        super().__init__(args)

        if args["net_type"] == "lavanet":
            self._network = LavaNet(args)
            self.clip_model = self._network.clip_model     
        else:
            raise ValueError('Unknown net: {}.'.format(args["net_type"]))

        self.args = args
        self.EPSILON = args["EPSILON"]
        self.epochs = args["epochs"]
        self.lrate = args["lrate"]
        self.batch_size = args["batch_size"]
        self.weight_decay = args["weight_decay"]
        self.num_workers = args["num_workers"]
        self.total_sessions = args["total_sessions"]
        self.output = args["output"]
        self.lambda_struct = args["lambda_struct"]
        self.warm_up = args["warm_up"]
        self.cls_mode = args["cls_mode"]
        self.temperature = args["temperature"]
        self.struct_align = args.get("structure_align", False)
        
        self.topk = 2  # origin is 5
        self.class_num = self._network.class_num
        self.classnames = self._network.classnames
        
        self.all_keys = []
    
    
    def after_task(self):
        self._old_network = self._network.copy().freeze()
        self._known_classes = self._total_classes
        logging.info('Exemplar size: {}'.format(self.exemplar_size))

    def incremental_train(self, data_manager, layer_ids=(11,)):
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)

        logging.info('Learning on {}-{}'.format(self._known_classes, self._total_classes))

        train_dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes), source='train',
                                                 mode='train')
        self.train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True,
                                       num_workers=self.num_workers)
        
        test_dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes), source='test', mode='test')
        
        self.test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False,
                                      num_workers=self.num_workers)
        
        if len(self._multiple_gpus) > 1:
            self._network = nn.DataParallel(self._network, self._multiple_gpus)
        
        self._train(self.train_loader, self.test_loader)
        if self.cls_mode == "mlfi":
            self.clustering(self.train_loader, layer_ids)
        else:
            self.clustering_Kmeans(self.train_loader)
        
        if len(self._multiple_gpus) > 1:
            self._network = self._network.module
    
    def _set_trainable_params(self):
        cur = str(self._cur_task)
        for name, param in self._network.named_parameters():
            train = False
            if f"classifier_pool.{cur}" in name:
                    train = True                    
            if f"anchor_key_pool.{cur}" in name or f"anchor_value_pool.{cur}" in name:
                    train = True                       
            if f"prompt_pool.{cur}" in name:
                train = True                
            param.requires_grad_(train)
    
    def _train(self, train_loader, test_loader):
        self._network.to(self._device)
        if self._old_network is not None:
            self._old_network.to(self._device)

        enabled = set()
        disabled = set()
        
        # Initialize classifier for the new task
        prev_classifier = self._network.classifier_pool[self._cur_task - 1]
        curr_classifier = self._network.classifier_pool[self._cur_task]
        curr_classifier.load_state_dict(prev_classifier.state_dict())
        
        self._set_trainable_params()
        
        for name, param in self._network.named_parameters():
            if param.requires_grad:
                enabled.add(name)
            else:
                disabled.add(name)
                
        print(f"Parameters to be updated ({len(enabled)}):")
        for name in sorted(enabled):
            print(f"  - {name}")
        
        print('All params:', count_parameters(self._network))
        print('Trainable params:', count_parameters(self._network, True))
    
        self.num_batches = len(train_loader)
        total_iterations = self.epochs * self.num_batches
        
        optimizer = AdamW(
            filter(lambda p: p.requires_grad, self._network.parameters()),
            lr=self.lrate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
        )
        scheduler = cosine_lr(
            optimizer, self.lrate, self.warm_up, total_iterations
        )
        self.train_function(train_loader, test_loader, optimizer, scheduler, total_iterations)



    def train_function(self, train_loader, test_loader, optimizer, scheduler, total_iterations):
        net = self._network.module if isinstance(self._network, nn.DataParallel) else self._network
        
        loss_meter = AverageMeter()
        ce_meter = AverageMeter()
        struct_meter = AverageMeter()
        acc_meter = AverageMeter()

        batches_per_epoch = len(train_loader)
        
        progress_bar = tqdm(range(total_iterations), desc="Training", dynamic_ncols=True)
        
        running_loss = 0.0
        running_correct = 0
        running_total = 0
        
        total_batch_time = 0.0  

        data_iter = iter(train_loader)
        
        for iteration in progress_bar:
            start_time = time.time()
            
            if iteration % self.num_batches == 0:
                data_iter = iter(train_loader)
            
            self._network.train()
            
            scheduler(iteration)
            
            _, inputs, targets = next(data_iter) 
            inputs, targets = inputs.to(self._device), targets.to(self._device)

            mask = (targets >= self._known_classes).nonzero().view(-1)
            inputs = torch.index_select(inputs, 0, mask)
            targets = torch.index_select(targets, 0, mask) - self._known_classes
            
            out = self._network(inputs, self._cur_task)  
            features = out['features']
            logits = out['logits']

            ce_loss = F.cross_entropy(logits, targets, label_smoothing=0.1)

            if self.struct_align:
                struct_l = torch.tensor(0.0, device=self._device)
                anchor_s = net.anchor_key_pool[self._cur_task]
                text_anch = net.text_anchors.to(self._device) 
                struct_l = structure_loss(features, anchor_s, text_anch, targets, self.temperature)
                struct_l = self.lambda_struct * struct_l
                loss = ce_loss + struct_l
            else:
                struct_l = torch.tensor(0.0, device=self._device)
                loss = ce_loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            _, preds = torch.max(logits, dim=1)
            preds_class = preds % self.class_num
            targets_class = targets % self.class_num
            correct = preds_class.eq(targets_class).cpu().sum().item()
            batch_acc = 100.0 * correct / max(len(targets), 1)
            
            batch_size = len(targets)
            loss_meter.update(loss.item(), batch_size)
            ce_meter.update(ce_loss.item(), batch_size)
            struct_meter.update(struct_l.item(), batch_size)
            acc_meter.update(batch_acc, batch_size)
            
            running_loss += loss.item()
            running_correct += correct
            running_total += batch_size
            
            current_lr = optimizer.param_groups[0]["lr"]
            
            end_time = time.time()  
            batch_time = end_time - start_time  #
            total_batch_time += batch_time  
            
            avg_batch_time = total_batch_time / (iteration + 1) 
            
            progress_bar.set_postfix({
                'LR': f"{current_lr:.6f}",
                'Loss': f"{loss_meter.avg:.3f}",
                'CE': f"{ce_meter.avg:.3f}",
                'Struct': f"{struct_meter.avg:.3f}",
                'Acc(%)': f"{acc_meter.avg:.2f}",
                'Time(s)': f"{avg_batch_time:.2f}"
            })
            
            if (iteration + 1) % batches_per_epoch == 0:
                epoch = (iteration + 1) // batches_per_epoch
                train_acc = 100.0 * running_correct / max(running_total, 1)
                avg_epoch_loss = running_loss / batches_per_epoch
                if epoch % 10 == 0:
                    self._network.eval()
                    test_acc = self._compute_accuracy_domain(self._network, test_loader, self._cur_task)
                else:
                    test_acc = None
                
                test_acc_str = f"{test_acc:.2f}" if test_acc is not None else "..."
                info = (
                    f"Task {self._cur_task}, "
                    f"Epoch {epoch}/{self.epochs} => "
                    f"Train_loss {avg_epoch_loss:.3f}, "
                    f"Train_acc {train_acc:.2f}, "
                    f"Test_acc {test_acc_str}"
                )
                tqdm.write(info)
                
                running_loss = 0.0
                running_correct, running_total = 0, 0
        

    def clustering_Kmeans(self, dataloader):
        features = []
        self._network.eval()
        self._network = self._network.to(self._device)
        for i, (_, inputs, targets) in enumerate(tqdm(dataloader, desc="Clustering feature extraction")):
            inputs, targets = inputs.to(self._device), targets.to(self._device)
            mask = (targets >= self._known_classes).nonzero().view(-1)
            inputs = torch.index_select(inputs, 0, mask)
            with torch.no_grad():
                feature = self._network.extract_vector(inputs)
            feature = feature / feature.norm(dim=-1, keepdim=True)
            features.append(feature)
        features = torch.cat(features, 0).cpu().detach().numpy()
        clustering = KMeans(n_clusters=5, random_state=0).fit(features)
        self.all_keys.append(torch.tensor(clustering.cluster_centers_).to(self._device))
        
    def clustering(self, dataloader, layer_ids=(6,)):
        features = []
        self._network.eval()
        self._network = self._network.to(self._device)
        print(f"Clustering on layers: {layer_ids}")
        for _, inputs, targets in dataloader:
            inputs, targets = inputs.to(self._device), targets.to(self._device)
            mask = (targets >= self._known_classes).nonzero().view(-1)
            inputs = torch.index_select(inputs, 0, mask)
            with torch.no_grad():
                feature = self._network.extract_multilayer_concat_feature(inputs, layer_ids)
    
            feature = feature / feature.norm(dim=-1, keepdim=True)
            features.append(feature)
            
        features = torch.cat(features, dim=0)  # [N, D]
        center = torch.mean(features, dim=0, keepdim=True) 
        self.all_keys.append(center.to(self._device))

    def eval_task(self):
        y_pred, y_true = self._eval_cnn(self.test_loader) # [N, topk], [N]
        cnn_accy = self._evaluate(y_pred, y_true)

        return cnn_accy
    
    def _evaluate(self, y_pred, y_true):
        ret = {}
        grouped = accuracy_domain(y_pred.T[0], y_true, self._known_classes, class_num=self.class_num)
        ret['grouped'] = grouped
        ret['top1'] = grouped['total']
        return ret

    def _compute_accuracy_domain(self, model, loader, task_id = None):
        model.eval()
        model = model.to(self._device)
        correct, total = 0, 0
        for i, (_, inputs, targets) in enumerate(tqdm(loader, desc="Evaluating", leave=False)):
            inputs = inputs.to(self._device)
            with torch.no_grad():
                outputs = model(inputs, task_id)
                outputs = outputs['logits']

            predicts = torch.max(outputs, dim=1)[1]
            correct += ((predicts % self.class_num).cpu() == (targets % self.class_num)).sum()
            total += len(targets)

        acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)
        return acc
    
                
    @torch.no_grad()
    def evaluate_till_now_accuracy(self, data_manager, cls_mode="knn", layer_ids=(11,)):
        net = self._network.module if isinstance(self._network, nn.DataParallel) else self._network
        net.eval()
        net = net.to(self._device)
        
        acc_dict = {}
        all_predictions = []  
        
        overall_correct = 0
        overall_total = 0
        overall_selection = 0
        
        avg_batch_times = []  
        print(f"Evaluating with cls_mode: {cls_mode}")
        for task_id in range(self._cur_task + 1):
            start_cls = sum(data_manager._increments[:task_id])
            end_cls = sum(data_manager._increments[:task_id + 1])
            cls_range = np.arange(start_cls, end_cls)

            test_dataset = data_manager.get_dataset(cls_range, source='test', mode='test')
            test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)

            correct, total = 0, 0 
            selection_correct = 0 
            top5_correct = 0
            total_time = 0.0
            total_batches = 0
            for _, inputs, targets in tqdm(test_loader, desc=f"[Eval] Task-{task_id} ({start_cls}-{end_cls-1})"):
                start = time.time()
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                
                if cls_mode == "knn":
                    feature = self._network.extract_vector(inputs)
                elif cls_mode == "mlfi":
                    feature = self._network.extract_multilayer_concat_feature(inputs, layer_ids=layer_ids)
                else:
                    raise ValueError(f"[Error] Unknown cls_mode: {cls_mode}. Must be 'mlfi' or 'knn'.")
                
                feature = feature / feature.norm(dim=-1, keepdim=True)
                
                taskselection = []
                for task_centers in self.all_keys:
                    tmpcentersbatch = []
                    for center in task_centers:
                        tmpcentersbatch.append((((feature - center) ** 2) ** 0.5).sum(1))
                    taskselection.append(torch.vstack(tmpcentersbatch).min(0)[0])

                selection = torch.vstack(taskselection).min(0)[1]
                
                if isinstance(self._network, nn.DataParallel):
                    outputs = self._network.module.interface(inputs, selection)
                else:
                    outputs = self._network.interface(inputs, selection)
                
                selection_correct += (selection == task_id).sum().item()
                preds = torch.max(outputs, dim=1)[1]
                correct += (preds % self.class_num == targets % self.class_num).sum().item()
                
                # Top-5 accuracy
                top5 = torch.topk(outputs, 5, dim=1)[1]
                # top5_correct += sum([targets[i] in top5[i] for i in range(targets.size(0))])
                top5_mod = top5 % self.class_num
                targets_mod = targets % self.class_num
                top5_correct += (top5_mod == targets_mod.unsqueeze(1)).any(dim=1).sum().item()
                 
                total += targets.size(0)
                total_time += time.time() - start   
                total_batches += 1

            overall_correct          += correct
            overall_total            += total
            overall_selection        += selection_correct
            
            acc = round(correct * 100.0 / total, 2)
            top5_acc = round(top5_correct * 100.0 / total, 2)
            selection_acc = round(selection_correct * 100.0 / total, 2)
            
            avg_time = total_time / total_batches if total_batches > 0 else 0
            avg_batch_times.append(avg_time)
            acc_dict[f"Task-{task_id}"] = {
                "Classification Acc": acc,
                "Selection Acc": selection_acc 
            }
            print(f"Accuracy for Task-{task_id} ({start_cls}-{end_cls-1}): {acc:.2f}%")
            print(f"Top-5 Accuracy: {top5_acc:.2f}%")
            print(f"Task Selection Accuracy (selection == task_id): {selection_acc:.2f}%")
            print(f"Avg batch time: {avg_time:.4f} s/batch")
        
        overall_acc          = round(overall_correct * 100.0 / overall_total, 2)
        task_accs = [acc_dict[f"Task-{i}"]["Classification Acc"] for i in range(self._cur_task + 1)]
        mean_task_acc = round(sum(task_accs) / len(task_accs), 2)
        overall_selection    = round(overall_selection * 100.0 / overall_total, 2)
        print("=" * 50)
        print(f"Mean Task Classification Accuracy(A_T): {mean_task_acc:.2f}%")
        print(f"Overall Classification Accuracy(A_A): {overall_acc:.2f}%")    
        print(f"Overall Selection Classification Accuracy: {overall_selection:.2f}%")  
        print(f"Avg batch time: {np.mean(avg_batch_times):.4f} s/batch")
        
        acc_dict["Overall"] = {
            "Classification Acc": overall_acc,
        }

        return acc_dict
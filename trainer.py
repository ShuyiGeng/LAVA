import os
import os.path
import copy
import time
import torch
from utils import factory
from utils.data_manager import DataManager
from torch.utils.data import DataLoader
import numpy as np
from utils.evaluation_utils import save_evaluation_results
import random

def train(args):
    seed_list = copy.deepcopy(args['seed'])
    device = copy.deepcopy(args['device'])

    for seed in seed_list:
        args['seed'] = seed
        args['device'] = device
        _train(args)


def _train(args):
    _set_random()
    _set_device(args)
    print_args(args)
    
    data_manager = DataManager(args['dataset'], args['shuffle'], args['seed'], args['init_cls'], args['increment'], args)
    args['class_order'] = data_manager._class_order
    
    model = factory.get_model(args['model_name'], args)

    start_task = 0
    B = np.full((data_manager.nb_tasks, data_manager.nb_tasks), np.nan)
    
    start_time = time.time()
    
    layer_ids = tuple(args.get("layer_ids", [9, 10, 11]))
    cls_mode = args.get("cls_mode", "mlfi")
    
    for task in range(start_task, data_manager.nb_tasks):
        model.incremental_train(data_manager, layer_ids = layer_ids) 
        acc_dict = model.evaluate_till_now_accuracy(data_manager, cls_mode, layer_ids)
        for prev_task in range(task + 1):
            acc = acc_dict[f"Task-{prev_task}"]["Classification Acc"]
            B[prev_task][task] = acc
        
        model.after_task()
        output_dir = args["output"]
        os.makedirs(output_dir, exist_ok=True) 
        torch.save(model, os.path.join(output_dir, "all_task_{}.pth".format(int(task))))
    
    end_time = time.time()
    elapsed_time = end_time - start_time

    elapsed_minutes = elapsed_time / 60
    print(f"\n[✓] Total training time: {elapsed_time:.2f} seconds ({elapsed_minutes:.2f} minutes)")
    
    save_evaluation_results(B, acc_dict, data_manager, output_dir)

def _set_device(args):
    device_type = args['device']
    gpus = []

    for device in device_type:
        if device_type == -1:
            device = torch.device('cpu')
        else:
            device = torch.device('cuda:{}'.format(device))

        gpus.append(device)

    args['device'] = gpus

def _set_random():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def print_args(args):
    for key, value in args.items():
        print(f"{key}: {value}")








import torch
import torch.nn as nn
import copy

from models.clip.prompt_learner import cfgc, load_clip_to_cpu, TextEncoder, PromptLearner
from utils.class_names import core50_classnames, domainnet_classnames, cddb_classnames, domainnet_templates, imagenet_classname
from models.clip import clip

import numpy as np
from sentence_transformers import SentenceTransformer
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch.nn.functional as nnf
import torch.nn.functional as F

from utils.loss_utils import compute_relative_encoding_cosine

import random
random.seed(1993)

import open_clip

TEMPLATES = [
    "A {class_name} that is {attr}",
    "A type of {class_name} which is {attr}",
    "A {class_name}, characterized by {attr}",
]

class Classifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(Classifier, self).__init__()
        self.linear = nn.Linear(input_dim, num_classes)
        self.dropout = nn.Dropout(p=0.5)
    def forward(self, x):
        x = self.dropout(x)
        x = self.linear(x)
        return x


class LavaNet(nn.Module):

    def __init__(self, args):
        super(LavaNet, self).__init__()
        self.cfg = cfgc()
        clip_model = load_clip_to_cpu(self.cfg)
        self.clip_model = clip_model

        self.image_encoder = clip_model.visual
        
        # self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        self.output_dim = 768
        
        self.tokenizer = open_clip.get_tokenizer('ViT-B-16')
        self.total_sessions = args["total_sessions"]
        self.text_model = args["text_model"]
        self.class_num = 1
        if args["dataset"] == "domainnet":
            self.class_num = 345
            self.classnames = domainnet_classnames
        elif args["dataset"] == "cddb":
            self.class_num = 2
            self.classnames = cddb_classnames
        elif args["dataset"] == "core50":
            self.class_num = 50
            self.classnames = core50_classnames
        elif args["dataset"] == "imagenet_r":
            self.class_num = 200
            self.classnames = imagenet_classname
        elif args["dataset"] == "imagenet_c":
            self.class_num = 200
            self.classnames = imagenet_classname
        elif args["dataset"] == "imagenet_cr":
            self.class_num = 200
            self.classnames = imagenet_classname
        else:
            raise ValueError('Unknown datasets: {}.'.format(args["dataset"]))
        
        if self.text_model == "clip":
            A = self.build_text_anchors_with_clip()
            print("build_text_anchors_with_clip")
        elif self.text_model == "sentence_transformer":
            A = self.build_text_anchors()  
            print("build_text_anchors_with_sentence_transformer")
            
        self.register_buffer("text_anchors", torch.from_numpy(A).float())
        
        num_anchors = A.shape[0]
        
        self.norm = nn.LayerNorm(self.output_dim)
        
        self.CDFA = args.get("CDFA", True)

        self.prompt_pool = nn.ModuleList([
            nn.Linear(args["embd_dim"], args["prompt_length"], bias=False)
            for i in range(args["total_sessions"])
        ])
                    
        self.anchor_key_pool = nn.ParameterList()
        self.anchor_value_pool = nn.ParameterList()
        for sess_id in range(self.total_sessions):
            key = torch.randn(num_anchors, self.output_dim)    # for similarity (like query-key)
            value = torch.randn(num_anchors, self.output_dim)  # for fusion (like attention-weighted value)
            self.anchor_key_pool.append(nn.Parameter(key))
            self.anchor_value_pool.append(nn.Parameter(value))

        self.classifier_pool = nn.ModuleList([
            Classifier(input_dim=self.output_dim, num_classes=self.class_num)
            for _ in range(args["total_sessions"])
        ])
        
        self.temperature = args["temperature"]

    

    def build_text_anchors(self):
        local_model_path = "./pretrain_models/all-MiniLM-L6-v2"
        text_encoder = SentenceTransformer(local_model_path)

        anchor_list = []
        for idx, cls_name in self.classnames.items():  
            vec = text_encoder.encode(cls_name, convert_to_numpy=True, show_progress_bar=False)
            anchor_list.append(vec)

        A = np.stack(anchor_list, axis=0)  # shape = (N_c, D_l)
        return A
    
    def build_text_anchors_with_clip(self):
        device = next(self.clip_model.parameters()).device
        all_class_names = [self.classnames[i] for i in sorted(self.classnames.keys())]

        text_input = clip.tokenize(all_class_names).to(device)

        self.clip_model = self.clip_model.to(device)

        with torch.no_grad():
            text_features = self.clip_model.encode_text(text_input)

        text_features = text_features.float().cpu().numpy()
        return text_features
    
     
    def extract_vector(self, image):
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        return image_features
    

    def extract_visual_features(self, image, layer_idx=9, cls_only=True, apply_ln=True, apply_proj=False, l2_norm=True):        

        visual, dtype = self.image_encoder, self.dtype
        x = image.type(dtype)

        # --- patch embed + pos + ln_pre ---
        x = visual.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0,2,1)
        x = torch.cat([visual.class_embedding.to(dtype).repeat(x.size(0),1,1), x], dim=1)
        x = x + visual.positional_embedding.to(dtype)
        x = visual.ln_pre(x)
        x = x.permute(1,0,2)                      

        # --- forward block(s) ---
        for i, block in enumerate(visual.transformer.resblocks):
            x = block(x)
            if layer_idx is not None and i == layer_idx:
                break                              

        x = x.permute(1,0,2)                      
        if cls_only:
            x = x[:,0,:]                           

        if apply_ln:
            x = visual.ln_post(x)
        if apply_proj and visual.proj is not None:
            x = x @ visual.proj

        if l2_norm:
            x = x / x.norm(dim=-1, keepdim=True)   

        return x


    def extract_multilayer_concat_feature(
            self,
            image,
            layer_ids=(10,),
            apply_ln=True,
            apply_proj=False,
            l2_norm=True):

        feats = [ self.extract_visual_features(image, layer_idx=lid, cls_only=True, apply_ln=apply_ln, apply_proj=apply_proj) for lid in layer_ids ]    
        feat = torch.cat(feats, dim=-1)   

        if l2_norm:
            feat = F.normalize(feat, dim=-1)
        return feat


    def forward(self, image, task_id = None):
        # prompt tuning
        image_features = self.image_encoder(image.type(self.dtype), self.prompt_pool[task_id].weight)          
        image_features = F.normalize(image_features, dim=-1)  # [B, D]
        
        # CA-CDFA
        if self.CDFA:
            key_anchors = torch.cat(list(self.anchor_key_pool[:task_id + 1]), dim=0)
            value_anchors = torch.cat(list(self.anchor_value_pool[:task_id + 1]), dim=0)
        else:
            key_anchors = self.anchor_key_pool[task_id]
            value_anchors = self.anchor_value_pool[task_id]

        rela_similarity = compute_relative_encoding_cosine(image_features, key_anchors)
        weights = F.softmax(rela_similarity / self.temperature, dim=-1)

        cross_domain_output = weights @ value_anchors       # [B, D]
        cross_domain_output = F.normalize(cross_domain_output, dim=-1)

        aug_image_features = image_features + cross_domain_output
        aug_image_features = F.normalize(aug_image_features, dim=-1)
        
        # classifier
        aug_logits = self.classifier_pool[task_id](aug_image_features)

        return {
            'logits': aug_logits,      
            'features': image_features,
        }
    
    def interface(self, image, selection):
        # prompt tuning
        instance_batch = torch.stack([i.weight for i in self.prompt_pool], 0)[selection, :, :]
        image_features = self.image_encoder(image.type(self.dtype), instance_batch)
        image_features = F.normalize(image_features, dim=-1)  # [B, D]
        
        # CA-CDFA
        aug_image_features = []
        for idx, sel in enumerate(selection):
            image_feat = image_features[idx:idx+1]  # shape: [1, D]
            
            if self.CDFA:
                all_key_anchors = torch.cat(list(self.anchor_key_pool[:sel + 1]), dim=0)      # [C*(sel+1), D]
                all_value_anchors = torch.cat(list(self.anchor_value_pool[:sel + 1]), dim=0)  # [C*(sel+1), D]
            else:
                all_key_anchors = self.anchor_key_pool[sel]      # [C, D]
                all_value_anchors = self.anchor_value_pool[sel]  # [C, D]

            rela_similarity = compute_relative_encoding_cosine(image_feat, all_key_anchors) / self.temperature  # [1, C*(sel+1)]
            weights = F.softmax(rela_similarity, dim=-1)
            
            cross_domain_output = weights @ all_value_anchors  # [1, D]
            cross_domain_output = F.normalize(cross_domain_output, dim=-1)
            
            aug_feat = image_feat + cross_domain_output
            aug_feat = F.normalize(aug_feat, dim=-1)
            aug_image_features.append(aug_feat.squeeze(0))

        aug_image_features = torch.stack(aug_image_features, dim=0)   # shape: [B, D]
        
        # classifier
        selectedlogits = [
            self.classifier_pool[sel](aug_image_features[idx:idx+1])
            for idx, sel in enumerate(selection)
        ]
        selectedlogit = torch.cat(selectedlogits, dim=0)

        return selectedlogit

    def copy(self):
        return copy.deepcopy(self)

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

        return self
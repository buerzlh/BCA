import random
import argparse
import wandb
from tqdm import tqdm
from datetime import datetime
from copy import deepcopy

import torch
import torch.nn.functional as F
import operator
import torch.nn as nn
import open_clip


import clip
from utils import *


class BCA:
    def __init__(self, init_centers, threshold1, init_count1, threshold2, init_count2):
        self.mu = init_centers.clone()
        self.M = self.mu.size(0)
        self.cluster_to_class_prob = torch.eye(self.M).half().cuda()
        
        ## hyperparameters
        self.thresholad1 = threshold1
        self.c1 = [init_count1] * self.M
        self.thresholad2 = threshold2
        self.c2 = [init_count2] * self.M

        ## Theoretically, it seems useless, but many methods are set up like this.
        self.tem = 100.
    
    def assign_label(self, image_feature):
        with torch.no_grad():

            # calculate P(x|u_m)
            P_x_um = self.tem * image_feature @ self.mu.t()
            if image_feature.size(0) > 1:
                batch_entropy = softmax_entropy(P_x_um)
                selected_idx = torch.argsort(batch_entropy, descending=False)[:int(batch_entropy.size()[0] * 0.1)]
                output = P_x_um[selected_idx]
                image_feature = image_feature[selected_idx].mean(0).unsqueeze(0)
                P_x_um = output.mean(0).unsqueeze(0)
            
            ## calculate P(u_m|x_i) =  P(x|u_m)/P(x)
            s1 =nn.Softmax(dim=1)(P_x_um)
            ## calculate (P(x|u_m)/P(x))*P(Y|u_m)
            f1 = s1 @ self.cluster_to_class_prob
            prob_max, pred  = torch.max(f1, dim=1)

            ## update model
            if prob_max > self.thresholad1:
                self.update_centers(image_feature, pred)
            if prob_max > self.thresholad2:
                self.update_prior(f1, pred)
        return pred
    
    def update_prior(self, soft_prob, pred):
        with torch.no_grad():  
            # theta = torch.acos(torch.dot(image_feature[0], self.centers[pred]))
            # if theta==0:
            #     return 
            # elif theta < self.thresholad:
            #     # self.centers[pred] = (self.count[pred]* self.centers + image_feature)/(self.count[pred]+1)
            #     alpha = 1./(self.count[pred]+1)
            #     numerator = torch.sin((1 - alpha) * theta) * self.centers[pred] + torch.sin(alpha * theta) * image_feature
            #     self.centers[pred] = numerator/torch.sin(theta) 
            # else:
            #     return
            #     self.centers = torch.cat((self.centers, image_feature),dim=0)
            #     self.v = torch.cat()
            
            self.cluster_to_class_prob[pred] = (self.c2[pred]*self.cluster_to_class_prob[pred] + soft_prob)/(self.c2[pred]+1)
            self.c2[pred] = self.c2[pred] + 1
    

    def update_centers(self, image_feature, pred):
        with torch.no_grad(): 
            self.mu[pred] = self.c1[pred] * self.mu[pred] + image_feature           ###try to use 球插值 
            self.c1[pred] = self.c1[pred] + 1
            self.mu[pred] = self.mu[pred] / self.c1[pred]
            self.mu[pred] = self.mu[pred] / torch.norm(self.mu[pred])




def get_arguments():
    """Get arguments of the test-time adaptation."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', dest='config', default='configs_vit', help='settings on specific dataset in yaml format.')
    parser.add_argument('--wandb-log', dest='wandb', action='store_true', help='Whether you want to log to wandb. Include this flag to enable logging.')
    parser.add_argument('--datasets', dest='datasets', type=str, default='fgvc/caltech101/stanford_cars/dtd/eurosat/oxford_flowers/food101/oxford_pets/sun397/ucf101', help="Datasets to process, separated by a slash (/). Example: I/A/V/R/S")
    parser.add_argument('--data-root', dest='data_root', type=str, default='/home/lihua_zhou/dataset', help='Path to the datasets directory. Default is ../data/')
    parser.add_argument('--backbone', dest='backbone', type=str, choices=['RN50', 'ViT-B/16', 'SigLIP', 'OpenCLIP'], default='ViT-B/16', help='CLIP model backbone to use: RN50 or ViT-B/16.')
    parser.add_argument('--coop', dest='coop', action='store_true', help='Whether you want to use CoOp weights for initialization.')

    args = parser.parse_args()

    return args

def get_clip_logits(image_features, clip_weights):
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)

    clip_logits = 100. * image_features @ clip_weights

    if image_features.size(0) > 1:
        batch_entropy = softmax_entropy(clip_logits)
        selected_idx = torch.argsort(batch_entropy, descending=False)[:int(batch_entropy.size()[0] * 0.1)]
        output = clip_logits[selected_idx]
        image_features = image_features[selected_idx].mean(0).unsqueeze(0)
        clip_logits = output.mean(0).unsqueeze(0)

        loss = avg_entropy(output)
        prob_map = output.softmax(1).mean(0).unsqueeze(0)
        pred = int(output.mean(0).unsqueeze(0).topk(1, 1, True, True)[1].t())
    else:
        loss = softmax_entropy(clip_logits)
        prob_map = clip_logits.softmax(1)
        pred = int(clip_logits.topk(1, 1, True, True)[1].t()[0])

    return image_features, clip_logits, loss, prob_map, pred



def run_test(clip_model, cluster_model, loader):
    with torch.no_grad():
        accuracies = []
        for i, (images, target) in enumerate(tqdm(loader, desc='Processed test images: ')):
            if isinstance(images, list):
                images = torch.cat(images, dim=0).cuda()
            else:
                images = images.cuda()
            target = target.cuda()
            image_features = clip_model.encode_image(images)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            pred = cluster_model.assign_label(image_features)
            accuracies += (pred==target).int().tolist()

            if i%1000==0:
                print("---- test accuracy: {:.2f}. ----\n".format(100*sum(accuracies)/len(accuracies)))
        print("---- test accuracy: {:.2f}. ----\n".format(100*sum(accuracies)/len(accuracies)))   
        return 100*sum(accuracies)/len(accuracies)
            

def main():
    args = get_arguments()
    config_path = args.config

    # Initialize CLIP model
    if args.backbone == 'RN50' or args.backbone == 'ViT-B/16':
        clip_model, preprocess = clip.load(args.backbone)
    elif args.backbone == 'SigLIP':
        clip_model, preprocess = create_model_from_pretrained('hf-hub:timm/ViT-SO400M-14-SigLIP')
    elif args.backbone == 'OpenCLIP':
        clip_model, _, preprocess = open_clip.create_model_and_transforms('hf-hub:laion/CLIP-ViT-L-14-laion2B-s32B-b82K')
        clip_model = clip_model.to('cuda')

    clip_model.eval()

    from logger import setup_logger
    setup_logger('./logger')
    datasets = args.datasets.split('/')
    each_acc = []
    str_acc =  []
    for dataset_name in datasets:
        random.seed(1)
        torch.manual_seed(1)
        print(f"Processing {dataset_name} dataset.")
        
        cfg = get_config_file(config_path, dataset_name)
        print("\nRunning dataset configurations:")
        print(cfg, "\n")
        print(args.coop)
        print(args.backbone)
        
        test_loader, classnames, template, cupl_path = build_test_data_loader(dataset_name, args.data_root, preprocess)
        clip_weights = clip_classifier(classnames, template, cupl_path, clip_model, args.coop, args.backbone)

        cluster_model = BCA(clip_weights.t(), threshold1=cfg['thr1'], init_count1=cfg['init_count1'], 
                                                     threshold2=cfg['thr2'], init_count2=cfg['init_count2'])
        acc = run_test(clip_model, cluster_model, test_loader)

        s = f"{dataset_name}: " +"{:.2f}.".format(acc)
        str_acc.append(s)
        each_acc.append(acc)


        
        print("")
        print("")
        print("")

    
    print(str_acc)
    print(np.mean(each_acc))


if __name__ == "__main__":
    main()